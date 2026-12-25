# SPDX-License-Identifier: Apache-2.0
import time
import traceback
from abc import ABC, abstractmethod

import torch

import fastvideo.envs as envs
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.lazy_module import LazyModule
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.validators import VerificationResult

logger = init_logger(__name__)


class StageVerificationError(Exception):
    pass


class PipelineStage(ABC):
    performance_component_metric: str | None = None
    _lazy_modules_to_release: tuple[LazyModule, ...] = ()

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return VerificationResult()

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return VerificationResult()

    def _run_verification(
        self,
        verification_result: VerificationResult,
        stage_name: str,
        verification_type: str,
    ) -> None:
        if verification_result.is_valid():
            return
        failed = verification_result.get_failed_fields()
        if not failed:
            return
        msg = (
            f"{verification_type.capitalize()} verification failed for {stage_name}: "
            f"Failed fields: {', '.join(failed)}\n"
            f"Details: {verification_result.get_failure_summary()}"
        )
        raise StageVerificationError(msg)

    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_logging(self, enable: bool):
        self._enable_logging = enable

    def __call__(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        cls_name = type(self).__name__
        stage_key = getattr(self, "_pipeline_stage_name", cls_name)
        stage_label = f"{stage_key}|{cls_name}"
        verify = getattr(fastvideo_args, "enable_stage_verification", False)

        if verify:
            try:
                self._run_verification(self.verify_input(batch, fastvideo_args), stage_label, "input")
            except Exception as exc:
                logger.error("Input verification failed for %s: %s", stage_label, exc)
                raise

        try:
            output = self._run_stage(batch, fastvideo_args, stage_key, cls_name, stage_label)
            if verify:
                try:
                    self._run_verification(self.verify_output(output, fastvideo_args), stage_label, "output")
                except Exception as exc:
                    logger.error("Output verification failed for %s: %s", stage_label, exc)
                    raise
        except BaseException:
            self._release_deferred_modules(stage_label)
            raise

        self._release_deferred_modules(stage_label)
        return output

    def _run_stage(
        self,
        batch: ForwardBatch,
        fastvideo_args: FastVideoArgs,
        stage_key: str,
        cls_name: str,
        stage_label: str,
    ) -> ForwardBatch:
        if not envs.FASTVIDEO_STAGE_LOGGING.get():
            return self.forward(batch, fastvideo_args)

        logger.info("[%s] Starting execution", stage_label)
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        try:
            result = self.forward(batch, fastvideo_args)
        except Exception as exc:
            if has_cuda:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error("[%s] Error during execution after %s ms: %s", stage_label, elapsed_ms, exc)
            logger.error("[%s] Traceback: %s", stage_label, traceback.format_exc())
            raise

        if has_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        logger.info("[%s] Execution completed in %s ms", stage_label, elapsed * 1000)

        if has_cuda:
            gib = 1024**3
            mib = 1024**2
            peak_alloc = torch.cuda.max_memory_allocated()
            peak_res = torch.cuda.max_memory_reserved()
            logger.info(
                "[%s] Memory peak_allocated=%.2f GiB reserved=%.2f GiB resident_after=%.2f GiB",
                stage_label,
                peak_alloc / gib,
                torch.cuda.memory_reserved() / gib,
                torch.cuda.memory_allocated() / gib,
            )
            batch.logging_info.add_stage_metric(stage_key, "peak_allocated_mb", peak_alloc / mib)
            batch.logging_info.add_stage_metric(stage_key, "peak_reserved_mb", peak_res / mib)
            torch.cuda.reset_peak_memory_stats()

        batch.logging_info.add_stage_execution_time(stage_key, elapsed)
        batch.logging_info.add_stage_metric(stage_key, "stage_class", cls_name)
        if self.performance_component_metric is not None:
            batch.logging_info.add_stage_metric(stage_key, "component_metric", self.performance_component_metric)
        return result

    def _release_deferred_modules(self, stage_label: str) -> None:
        for mod in self._lazy_modules_to_release:
            try:
                mod.release()
            except Exception:
                logger.exception("Failed to release deferred module after %s", stage_label)

    @abstractmethod
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        raise NotImplementedError
