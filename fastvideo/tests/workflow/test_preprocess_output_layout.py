# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fastvideo.configs.configs import PreprocessConfig
from fastvideo.workflow.preprocess import preprocess_workflow as workflow


def test_mixkit_advertises_only_training_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = PreprocessConfig(dataset_output_dir=str(tmp_path))
    state = SimpleNamespace(fastvideo_args=SimpleNamespace(preprocess_config=config))
    monkeypatch.setattr(workflow, "get_world_rank", lambda: 0)
    workflow.PreprocessWorkflow.prepare_system_environment(state)

    training_shard = Path(state.training_dataset_output_dir) / "part.parquet"
    validation_shard = Path(state.validation_dataset_output_dir) / "part.parquet"
    pq.write_table(pa.table({"id": [1]}), training_shard)
    pq.write_table(pa.table({"id": [2]}), validation_shard)
    assert sorted(pq.read_table(tmp_path, columns=["id"])["id"].to_pylist()) == [1, 2]

    script = Path(__file__).resolve().parents[3] / (
        "examples/training/finetune/wan_t2v_1.3B/mixkit/preprocess_mixkit_data.sh"
    )
    train_data_line = next(line for line in script.read_text(encoding="utf-8").splitlines() if "Train data:" in line)
    advertised_dir = tmp_path / train_data_line.split("${DATA_ROOT}/", 1)[1].rstrip('"')
    assert pq.read_table(advertised_dir, columns=["id"])["id"].to_pylist() == [1]
