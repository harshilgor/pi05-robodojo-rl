"""Stops joint readings from being cut off.

pi0.5 reads each joint as a number from 0 to 255 covering the range seen in the real demos. Anything outside became -1 or 255,
which misplaced the hand by about 7 cm while plugging in with a tilted grip. With ON, the same scale simply continues past the ends.
Readings inside the range give exactly the same text, so a policy trained before this change sees no difference there.
"""
import numpy as np

ON = False


def numbers(state):
    state = np.asarray(state)
    old = np.digitize(state, bins=np.linspace(-1, 1, 256+1)[:-1])-1
    if not ON:
        return old
    more = np.clip(np.floor((state.astype(np.float64)+1)*128), -256, 511).astype(int)
    return np.where((state < -1) | (state >= 1), more, old)


def install():
    from openpi.models.tokenizer import PaligemmaTokenizer as T
    original = T.tokenize
    if getattr(original, 'wide', False):
        return

    def tokenize(self, prompt, state=None):
        if state is None or not ON:
            return original(self, prompt, state)
        text = prompt.strip().replace('_', ' ').replace('\n', ' ')
        tokens = self._tokenizer.encode(f"Task: {text}, State: {' '.join(map(str, numbers(state)))};\nAction: ", add_bos=True)
        if len(tokens) > self._max_len:
            raise ValueError('Prompt too long')
        pad = self._max_len-len(tokens)
        return np.asarray(tokens+[False]*pad), np.asarray([True]*len(tokens)+[False]*pad)
    tokenize.wide = True
    T.tokenize = tokenize


def check(tokenizer, rng=np.random.default_rng(0)):
    """Readings inside the range must produce identical tokens, and readings outside must not."""
    global ON
    keep = ON
    try:
        for k in range(20):
            state = rng.uniform(-1, .999, 32)
            ON = False
            a = tokenizer.tokenize('Plug in the charger.', state)
            ON = True
            b = tokenizer.tokenize('Plug in the charger.', state)
            if not all(np.array_equal(x, y) for x, y in zip(a, b)):
                raise RuntimeError('Joint reading fix changes normal readings')
        state[0] = 1.4
        if np.array_equal(tokenizer.tokenize('Plug in the charger.', state)[0], b[0]):
            raise RuntimeError('Joint reading fix has no effect')
    finally:
        ON = keep
    print('JOINT READINGS normal ones unchanged, extended ones differ', flush=True)
