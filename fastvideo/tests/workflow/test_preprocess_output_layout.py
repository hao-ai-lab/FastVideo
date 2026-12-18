# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fastvideo.configs.configs import PreprocessConfig
from fastvideo.dataset import parquet_dataset_map_style as parquet_dataset
from fastvideo.workflow.preprocess import preprocess_workflow as workflow


def test_mixkit_advertises_only_training_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = PreprocessConfig(dataset_output_dir=str(tmp_path))
    state = SimpleNamespace(fastvideo_args=SimpleNamespace(preprocess_config=config))
    monkeypatch.setattr(workflow, "get_world_rank", lambda: 0)
    monkeypatch.setattr(parquet_dataset, "get_world_rank", lambda: 0)
    monkeypatch.setattr(parquet_dataset, "get_world_group", lambda: SimpleNamespace(barrier=lambda: None))
    workflow.PreprocessWorkflow.prepare_system_environment(state)

    training_shard = Path(state.training_dataset_output_dir) / "part.parquet"
    validation_shard = Path(state.validation_dataset_output_dir) / "part.parquet"
    pq.write_table(pa.table({"id": [1]}), training_shard)
    pq.write_table(pa.table({"id": [2]}), validation_shard)
    files, row_counts = parquet_dataset.get_parquet_files_and_length(str(tmp_path))
    assert files == (str(training_shard.resolve()), str(validation_shard.resolve()))
    assert row_counts == (1, 1)

    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "examples/training/finetune/wan_t2v_1.3B/mixkit/preprocess_mixkit_data.sh"
    script_lines = script.read_text(encoding="utf-8").splitlines()
    train_data_line = next(line for line in script_lines if "Train data:" in line)
    advertised_dir = train_data_line.split("${DATA_ROOT}/", 1)[1].rstrip('"')
    files, row_counts = parquet_dataset.get_parquet_files_and_length(str(tmp_path / advertised_dir))
    assert files == (str(training_shard.resolve()),)
    assert row_counts == (1,)

    instruction = f"Point your training script's data path at the {advertised_dir} directory."
    assert f'echo "{instruction}"' in script_lines
