from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable, Iterable
from datetime import timedelta

import numpy as np

from realtime_multilingual_asr_router.config import get_settings
from realtime_multilingual_asr_router.coordinator.state import LIDResultEvent, SessionState
from realtime_multilingual_asr_router.lid.voxlingua import VoxLinguaLID

logger = logging.getLogger(__name__)


class ProgressiveLIDScheduler:
    """Schedule progressive LID windows after each VAD pause boundary."""

    DEFAULT_POLL_INTERVAL = 0.02

    def __init__(
        self,
        lid: VoxLinguaLID,
        *,
        sample_rate: int | None = None,
        windows: Iterable[int] | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        on_result: Callable[[LIDResultEvent], None] | None = None,
    ) -> None:
        settings = get_settings()
        self._lid = lid
        self._sample_rate = sample_rate or settings.sample_rate
        self._windows = list(settings.progressive_windows if windows is None else windows)
        if not self._windows:
            raise ValueError("windows must not be empty")
        self._poll_interval = poll_interval
        self._on_result = on_result
        self._inference_lock = asyncio.Lock()

    def schedule_windows(self, session_state: SessionState, *, boundary_sample: int) -> None:
        if boundary_sample < 0:
            raise ValueError("boundary_sample must be non-negative")
        session_state.audio_buffer.arm_segment_retention(
            segment_start_sample=boundary_sample,
            horizon_samples=self.max_horizon_samples(),
        )

        boundary_seconds = boundary_sample / self._sample_rate
        boundary_utc = (session_state.created_at + timedelta(seconds=boundary_seconds)).isoformat()
        logger.info(
            "session_id=%s | component=LID_scheduler | event=windows_scheduled | "
            "boundary=%s | boundary_seconds=%s | boundary_utc=%s | windows=%s",
            session_state.session_id,
            boundary_sample,
            f"{boundary_seconds:.3f}",
            boundary_utc,
            self._windows,
        )

        for window_seconds in self._windows:
            task = asyncio.create_task(
                self._run_window(
                    session_state,
                    boundary_sample=boundary_sample,
                    window_seconds=window_seconds,
                )
            )
            session_state.add_lid_task(task)

    async def finalize_segment(
        self,
        session_state: SessionState,
        *,
        segment_start_sample: int,
        segment_end_sample: int,
    ) -> None:
        if segment_start_sample < 0 or segment_end_sample < 0:
            raise ValueError("segment samples must be non-negative")
        if segment_end_sample < segment_start_sample:
            raise ValueError("segment_end_sample must be >= segment_start_sample")

        await session_state.cancel_all_lid_tasks()

        capped_end_sample = segment_end_sample
        horizon_end_sample = segment_start_sample + self.max_horizon_samples()
        if capped_end_sample > horizon_end_sample:
            logger.info(
                "session_id=%s | component=LID_scheduler | event=segment_range_capped | "
                "segment_start=%s | requested_end=%s | capped_end=%s",
                session_state.session_id,
                segment_start_sample,
                segment_end_sample,
                horizon_end_sample,
            )
            capped_end_sample = horizon_end_sample

        max_window_seconds = max(self._windows)
        latest_max_window = session_state.latest_lid_result(max_window_seconds)
        if latest_max_window is not None and latest_max_window.boundary_sample == segment_start_sample:
            logger.info(
                "session_id=%s | component=LID_scheduler | event=segment_lid_skipped | "
                "reason=max_window_completed | window=%s | boundary_sample=%s | boundary_seconds=%s",
                session_state.session_id,
                max_window_seconds,
                segment_start_sample,
                f"{(segment_start_sample / self._sample_rate):.3f}",
            )
            session_state.audio_buffer.release_segment_retention()
            return

        await self._run_lid_inference(
            session_state,
            start_sample=segment_start_sample,
            end_sample=capped_end_sample,
            window_label="segment",
            boundary_sample=segment_end_sample,
            window_seconds=None,
        )
        session_state.audio_buffer.release_segment_retention()

    def max_horizon_samples(self) -> int:
        if not self._windows:
            raise ValueError("Scheduler has no configured windows")
        return int(max(self._windows) * self._sample_rate)

    async def _run_window(
        self,
        session_state: SessionState,
        *,
        boundary_sample: int,
        window_seconds: int,
    ) -> None:
        if window_seconds <= 0:
            return

        end_sample = boundary_sample + int(window_seconds * self._sample_rate)

        try:
            await self._wait_for_samples(session_state, end_sample)
            await self._run_lid_inference(
                session_state,
                start_sample=boundary_sample,
                end_sample=end_sample,
                window_label=f"{window_seconds}s",
                boundary_sample=boundary_sample,
                window_seconds=window_seconds,
            )
        except asyncio.CancelledError:
            return

    async def _wait_for_samples(self, session_state: SessionState, end_sample: int) -> None:
        while session_state.sample_counter < end_sample:
            await asyncio.sleep(self._poll_interval)

    async def _run_lid_inference(
        self,
        session_state: SessionState,
        *,
        start_sample: int,
        end_sample: int,
        window_label: str,
        boundary_sample: int,
        window_seconds: int | None,
    ) -> None:
        try:
            audio_bytes = session_state.audio_buffer.get_range(start_sample, end_sample)
        except ValueError as exc:
            start_seconds = start_sample / self._sample_rate
            end_seconds = end_sample / self._sample_rate
            logger.warning(
                "session_id=%s | component=LID | event=buffer_missing | "
                "start=%s | end=%s | start_seconds=%s | end_seconds=%s | error=%s",
                session_state.session_id,
                start_sample,
                end_sample,
                f"{start_seconds:.3f}",
                f"{end_seconds:.3f}",
                exc,
            )
            return

        if not audio_bytes:
            start_seconds = start_sample / self._sample_rate
            end_seconds = end_sample / self._sample_rate
            logger.warning(
                "session_id=%s | component=LID | event=empty_audio | "
                "start=%s | end=%s | start_seconds=%s | end_seconds=%s",
                session_state.session_id,
                start_sample,
                end_sample,
                f"{start_seconds:.3f}",
                f"{end_seconds:.3f}",
            )
            return

        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        start_time = time.perf_counter()
        try:
            async with self._inference_lock:
                result = await asyncio.to_thread(
                    self._lid.classify_constrained,
                    audio,
                    self._sample_rate,
                    session_state.languages,
                )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(
                "session_id=%s | component=LID | event=inference_failed | window=%s | error=%s",
                session_state.session_id,
                window_label,
                exc,
            )
            return
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        start_seconds = start_sample / self._sample_rate
        end_seconds = end_sample / self._sample_rate
        boundary_seconds = boundary_sample / self._sample_rate

        logger.info(
            "session_id=%s | component=LID | event=detection | "
            "window=%s | language=%s | confidence=%s | duration_ms=%s | "
            "boundary_sample=%s | boundary_seconds=%s | start_seconds=%s | end_seconds=%s | window_seconds=%s",
            session_state.session_id,
            window_label,
            result.language,
            result.confidence,
            duration_ms,
            boundary_sample,
            f"{boundary_seconds:.3f}",
            f"{start_seconds:.3f}",
            f"{end_seconds:.3f}",
            window_seconds,
        )
        if result.constrained_distribution is not None:
            dist_sum = sum(result.constrained_distribution.values())
            logger.debug(
                "session_id=%s | component=LID | event=constrained_distribution | "
                "window=%s | distribution=%s | sum=%.4f",
                session_state.session_id,
                window_label,
                result.constrained_distribution,
                dist_sum,
            )

        if self._on_result is not None:
            event = LIDResultEvent(
                session_id=session_state.session_id,
                boundary_sample=boundary_sample,
                start_sample=start_sample,
                end_sample=end_sample,
                window_seconds=window_seconds,
                window_label=window_label,
                language=result.language,
                confidence=result.confidence,
                duration_ms=duration_ms,
            )
            try:
                maybe_awaitable = self._on_result(event)
                if inspect.isawaitable(maybe_awaitable):
                    logger.debug(
                        "session_id=%s | component=LID | event=callback_async_scheduled | window=%s",
                        session_state.session_id,
                        window_label,
                    )
                    asyncio.create_task(maybe_awaitable)
                else:
                    logger.debug(
                        "session_id=%s | component=LID | event=callback_sync_completed | window=%s",
                        session_state.session_id,
                        window_label,
                    )
            except Exception as exc:
                logger.warning(
                    "session_id=%s | component=LID | event=callback_failed | window=%s | error=%s",
                    session_state.session_id,
                    window_label,
                    exc,
                )
