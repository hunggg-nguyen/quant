from typer.testing import CliRunner

from lab.cli import app


def test_kafka_option_reads_lab_kafka_env():
    out = CliRunner().invoke(app, ["svc", "engine", "--help"], env={"COLUMNS": "200"}).output
    assert "LAB_KAFKA" in out
