"""Single-pass MLX decoder using the same CT2 weights and timestamp rules as the other devices."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_whisper import decoding, whisper
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.tokenizer import get_tokenizer

from ..pipeline.segments import WindowDecode, decode_segments
from ..pipeline.transcribe import DecodeOptions
from .ct2_weights import UnsupportedModel, dimensions, iter_whisper_weights, read_index

logger = logging.getLogger(__name__)

COMPUTE_TYPES = ("float16", "float32")


class RepetitionPenalty(decoding.LogitFilter):  # type: ignore[misc]
    """CTranslate2's rule: the logit of every token already in the sequence is divided by the penalty when it is
    positive and multiplied by it when it is negative."""

    def __init__(self, penalty: float, n_vocab: int) -> None:
        self.penalty = penalty
        self.n_vocab = n_vocab

    def apply(self, logits: mx.array, tokens: mx.array) -> mx.array:
        seen = np.zeros((tokens.shape[0], self.n_vocab), dtype=bool)
        np.put_along_axis(seen, np.asarray(tokens), True, axis=1)
        penalized = mx.where(logits > 0, logits / self.penalty, logits * self.penalty)
        return mx.where(mx.array(seen), penalized, logits)


@contextmanager
def _decoding_with(penalty: float) -> Iterator[None]:
    """mlx-whisper builds its logit filters inside ``DecodingTask``; add ours for the duration of one call."""
    if penalty == 1.0:
        yield
        return
    original = decoding.DecodingTask

    class PenalizedTask(original):  # type: ignore[misc, valid-type]
        def __init__(self, model: Any, options: Any) -> None:
            super().__init__(model, options)
            # First, like CTranslate2: the timestamp rules must judge the penalized distribution.
            self.logit_filters.insert(0, RepetitionPenalty(penalty, model.dims.n_vocab))

    decoding.DecodingTask = PenalizedTask
    try:
        yield
    finally:
        decoding.DecodingTask = original


def load_weights(model_dir: Path, dtype: Any) -> Any:
    """Build mlx-whisper's model from a CTranslate2 model directory."""
    path = model_dir / "model.bin"
    index = read_index(path)
    dims = dimensions(path, index)
    model = whisper.Whisper(whisper.ModelDimensions(**vars(dims)), dtype)

    parameters: list[tuple[str, Any]] = []
    tree_flatten(model.parameters(), destination=parameters)
    expected = {
        name: tuple(value.shape)
        for name, value in parameters
        if name != "alignment_heads" and not name.rsplit(".", 1)[-1].startswith("_")
    }
    weights: list[tuple[str, mx.array]] = []
    for name, value in iter_whisper_weights(path, index, dims):
        if value.ndim == 3:
            value = value.swapaxes(1, 2)  # (out, in, kernel) -> MLX's (out, kernel, in)
        if expected.get(name) != tuple(value.shape):
            raise UnsupportedModel(
                f"{name} has the shape {tuple(value.shape)}, the model expects {expected.get(name)}"
            )
        weights.append((name, mx.array(value).astype(dtype)))
        mx.eval(weights[-1][1])  # convert now, so the float32 copy can be freed before the next one is read
    missing = expected.keys() - {name for name, _ in weights}
    if missing:
        raise UnsupportedModel(f"the model file has no weights for {', '.join(sorted(missing)[:5])}")

    model.update(tree_unflatten(weights))
    mx.eval(model.parameters())
    return model


class MlxWhisper:
    device = "mlx"

    def __init__(self, model_dir: Path, compute_type: str = "float16") -> None:
        if compute_type not in COMPUTE_TYPES:
            raise ValueError(
                f"compute type {compute_type!r} is not available on MLX; use one of {', '.join(COMPUTE_TYPES)}"
            )
        self._fp16 = compute_type == "float16"
        self._dtype = mx.float16 if self._fp16 else mx.float32
        self._model = load_weights(model_dir, self._dtype)

    def _mel(self, audio: np.ndarray) -> mx.array:
        mel = log_mel_spectrogram(audio, n_mels=self._model.dims.n_mels, padding=N_SAMPLES)
        content = mel.shape[-2] - N_FRAMES
        return pad_or_trim(mel[: min(N_FRAMES, content)], N_FRAMES, axis=-2).astype(self._dtype)

    def decode_windows(self, windows: Sequence[np.ndarray], options: DecodeOptions) -> list[WindowDecode]:
        if options.beam_size > 1:
            logger.warning("MLX has no beam search; using greedy decoding")
        model = self._model
        tokenizer = get_tokenizer(
            model.is_multilingual,
            num_languages=model.num_languages,
            language=options.language,
            task=options.task,
        )
        limit = min(options.max_new_tokens, model.dims.n_text_ctx // 2)
        params = decoding.DecodingOptions(
            language=options.language,
            task=options.task,
            fp16=self._fp16,
            temperature=options.temperature,
            max_initial_timestamp=options.max_initial_timestamp,
            sample_len=limit,
            prompt=options.initial_prompt,
        )
        mels = mx.stack([self._mel(audio) for audio in windows])
        with _decoding_with(options.repetition_penalty):
            results = decoding.decode(model, mels, params)
        return [
            decode_segments(
                r.tokens,
                tokenizer.timestamp_begin,
                tokenizer.decode,
                token_limit=limit,
                avg_logprob=float(r.avg_logprob),
                no_speech_prob=float(r.no_speech_prob),
                compression_ratio=float(r.compression_ratio),
                temperature=r.temperature,
            )
            for r in results
        ]
