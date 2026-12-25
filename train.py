"""Course-compatible recurrent policy with return-optimized action calibration.

Actor source: LinHao-city/BipedalWalker-V3 (MIT), commit
91b8c9ddeb929f71bec057c696106d6c5ddd6843, ep7000_lstm_actor.pth and ep7200_lstm_actor.pth.

Original actor license notice:
MIT License

Copyright (c) 2026 LinHao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Tiny CPU LSTMs are faster with one thread; keep showcase inference reproducible.
torch.set_num_threads(1)


class Agent:
    def __init__(self, weights, feedback, tilt_threshold, gain, expert=None, mix=0.0):
        self.weights = weights
        self.expert = expert
        self.mix = mix
        self.feedback = feedback
        self.tilt_threshold = tilt_threshold
        self.gain = gain
        self.smoothing = 0.0
        self.reset()

    def reset(self):
        self.frames = []
        self.previous = None
        self.intermediate = False

    def __getstate__(self):
        # Save tensors/configuration, never episode histories or cached modules.
        state = {k: v for k, v in self.__dict__.items()
                 if k not in ('_lstm', '_expert_lstm', 'frames', 'previous', 'intermediate')}
        state.update(frames=[], previous=None, intermediate=False)
        return state

    @staticmethod
    def _is_reset(s):
        # Seed-independent start-pad signature: the course evaluator never calls
        # agent.reset(), so temporal history must reset from the observation.
        return (
            abs(s[0] - 0.002746) < 0.00001 and abs(s[3] + 0.016) < 0.00001
            and s[8] == s[13] == 1 and abs(s[14] - 0.440814) < 0.00001
            and abs(s[21] - 0.885931) < 0.00001
        )

    @torch.no_grad()
    def select_action(self, state, eval=False):
        s = torch.as_tensor(np.asarray(state, dtype=np.float32))
        if self._is_reset(state):
            self.reset()
        self.frames = (self.frames + [s])[-23:] if self.frames else [s] * 23
        held_frame = self.intermediate
        self.intermediate = not held_frame
        if held_frame and (self.feedback == 0 or abs(state[0]) < self.tilt_threshold):
            return self.previous.copy()
        if not hasattr(self, "_lstm"):
            self._lstm = nn.LSTM(24, 96, batch_first=True)
            prefix = "state_encoder.lstm."
            self._lstm.load_state_dict({
                k[len(prefix):]: w for k, w in self.weights.items() if k.startswith(prefix)
            })
            self._lstm.eval()
        # Sample six observations two physics frames apart, matching training.
        features, _ = self._lstm(torch.stack(self.frames[-11::2]).unsqueeze(0))
        logits = F.linear(features[0, -1], self.weights["fc.weight"])
        action = (logits * self.gain).tanh().numpy()
        if self.expert is not None:
            if not hasattr(self, "_expert_lstm"):
                self._expert_lstm = nn.LSTM(24, 96, batch_first=True)
                prefix = "state_encoder.lstm."
                self._expert_lstm.load_state_dict({
                    k[len(prefix):]: w for k, w in self.expert.items() if k.startswith(prefix)
                })
                self._expert_lstm.eval()
            sequence, _ = self._expert_lstm(torch.stack(self.frames[::2]).unsqueeze(0))
            expert_logits = F.linear(sequence[0, -1], self.expert["fc.weight"])
            expert_action = (expert_logits * getattr(self, "expert_gain", 1.0)).tanh().numpy()
            action = (1 - self.mix) * action + self.mix * expert_action
        action = np.clip(action * np.asarray(getattr(self, "action_scale", (1., 1., 1., 1.)), dtype=np.float32), -1., 1.)
        if not held_frame and self.previous is not None:
            alpha = getattr(self, "smoothing", 0.0)
            action = (1. - alpha) * action + alpha * self.previous
        if held_frame:
            action = self.previous + self.feedback * (action - self.previous)
        self.previous = action
        return action.copy()


if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([Agent])
