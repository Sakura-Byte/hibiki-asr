"""One CTranslate2 generation per batch, with no seek or implicit retries."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.transcribe import get_compression_ratio, get_suppressed_tokens

from ..pipeline.segments import WindowDecode, decode_segments
from ..pipeline.transcribe import DecodeOptions


class Ct2Whisper:
    def __init__(self, model_dir: Path, device: str, compute_type: str, cpu_threads: int) -> None:
        self.device = device
        self._model = WhisperModel(
            str(model_dir), device=device, compute_type=compute_type, cpu_threads=cpu_threads
        )

    def decode_windows(self, windows: Sequence[np.ndarray], options: DecodeOptions) -> list[WindowDecode]:
        model = self._model
        tokenizer = Tokenizer(
            model.hf_tokenizer, model.model.is_multilingual, task=options.task, language=options.language
        )
        previous = tokenizer.encode(" " + options.initial_prompt.strip()) if options.initial_prompt else []
        prompt = model.get_prompt(tokenizer, previous_tokens=previous, without_timestamps=False)
        features = np.stack([pad_or_trim(model.feature_extractor(audio)[..., :-1]) for audio in windows])
        limit = min(options.max_new_tokens, model.max_length - len(prompt))
        results = model.model.generate(
            model.encode(features),
            [prompt] * len(windows),
            beam_size=1 if options.temperature else options.beam_size,
            sampling_temperature=options.temperature or 1.0,
            sampling_topk=0 if options.temperature else 1,
            repetition_penalty=options.repetition_penalty,
            max_length=len(prompt) + limit,
            max_initial_timestamp_index=round(options.max_initial_timestamp / model.time_precision),
            suppress_tokens=get_suppressed_tokens(tokenizer, [-1]),
            return_scores=True,
            return_no_speech_prob=True,
        )
        decoded = []
        for result in results:
            tokens = result.sequences_ids[0]
            decoded.append(
                decode_segments(
                    tokens,
                    tokenizer.timestamp_begin,
                    tokenizer.decode,
                    token_limit=limit,
                    avg_logprob=result.scores[0] * len(tokens) / (len(tokens) + 1),
                    no_speech_prob=result.no_speech_prob,
                    compression_ratio=get_compression_ratio(tokenizer.decode(tokens).strip()),
                    temperature=options.temperature,
                )
            )
        return decoded
