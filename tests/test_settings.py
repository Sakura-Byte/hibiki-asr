"""Settings: layering, validation, the serving guard, and editing the config file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hibiki_asr.settings import (
    RuntimeSettings,
    Settings,
    config_file_path,
    default_config_dir,
    default_data_dir,
    load_settings,
    runtime_settings_path,
    save_runtime_settings,
    sync_runtime_setting,
    write_config_value,
)

NO_FILE = Path("/nonexistent/hibiki-asr.toml")


def load(env=None, overrides=None, path: Path = NO_FILE) -> Settings:
    return load_settings(env=env or {}, overrides=overrides, config_path=path)


def test_defaults_are_safe_and_zero_config() -> None:
    s = load()
    assert (s.host, s.port, s.token) == ("127.0.0.1", 8001, None)  # loopback: works without any setup
    assert (s.device, s.compute_type, s.allow_cpu_fallback) == ("auto", "auto", True)
    assert (s.download_threads, s.hf_endpoint, s.hf_mirrors) == (
        4,
        "https://huggingface.co",
        ["https://hf-mirror.com"],
    )
    assert (s.vad.threshold, s.vad.min_silence_duration_ms, s.merge.max_gap_ms) == (0.5, 100, 2000)
    assert s.resolved_models_dir == s.data_dir / "models"


def test_sources_are_layered_file_then_env_then_command_line(tmp_path: Path) -> None:
    config = tmp_path / "c.toml"
    config.write_text('port = 9001\ndevice = "cpu"\n[vad]\nthreshold = 0.3\nspeech_pad_ms = 50\n')

    s = load(
        env={"HIBIKI_ASR_DEVICE": "cuda", "HIBIKI_ASR_VAD__THRESHOLD": "0.7"},
        overrides={"port": 9100},
        path=config,
    )

    assert s.port == 9100  # command line beats the file
    assert s.device == "cuda"  # environment beats the file
    assert (
        s.vad.threshold == 0.7 and s.vad.speech_pad_ms == 50
    )  # nested values merge instead of replacing the table


def test_command_line_values_that_were_not_given_do_not_override() -> None:
    assert load(env={"HIBIKI_ASR_PORT": "9002"}, overrides={"port": None, "host": None}).port == 9002


def test_environment_values_are_typed() -> None:
    s = load(
        env={
            "HIBIKI_ASR_ALLOW_CPU_FALLBACK": "false",
            "HIBIKI_ASR_DOWNLOAD_THREADS": "8",
            "HIBIKI_ASR_CHUNK_TARGET_S": "20",
        }
    )
    assert (s.allow_cpu_fallback, s.download_threads, s.chunk_target_s) == (False, 8, 20.0)


def test_standard_huggingface_variables_are_honoured_but_ours_win() -> None:
    s = load(env={"HF_ENDPOINT": "https://hf-mirror.com", "HF_TOKEN": "hf_abc"})
    assert (s.hf_endpoint, s.hf_token) == ("https://hf-mirror.com", "hf_abc")
    both = load(env={"HF_ENDPOINT": "https://a.example", "HIBIKI_ASR_HF_ENDPOINT": "https://b.example"})
    assert both.hf_endpoint == "https://b.example"


def test_variables_that_only_name_a_runtime_or_an_install_are_not_settings() -> None:
    # HIBIKI_ASR_VARIANT names the runtime of a Docker image (provision/state.py); HIBIKI_ASR_REF and
    # HIBIKI_ASR_INSTALL_VARIANT are read by install.sh and install.ps1. None of them may fail every command.
    env = {
        "HIBIKI_ASR_VARIANT": "cuda12",
        "HIBIKI_ASR_REF": "v0.1.0",
        "HIBIKI_ASR_INSTALL_VARIANT": "cpu",
        "HIBIKI_ASR_PORT": "9001",
    }
    assert load(env=env).port == 9001


def test_mirrors_can_be_a_comma_separated_string() -> None:
    mirrors = load(env={"HIBIKI_ASR_HF_MIRRORS": "https://a.example, https://b.example"}).hf_mirrors
    assert mirrors == ["https://a.example", "https://b.example"]


def test_device_and_log_level_are_case_insensitive() -> None:
    s = load(env={"HIBIKI_ASR_DEVICE": " CUDA ", "HIBIKI_ASR_LOG_LEVEL": "debug"})
    assert (s.device, s.log_level) == ("cuda", "DEBUG")


@pytest.mark.parametrize(
    "env",
    [
        {"HIBIKI_ASR_DEVICE": "tpu"},
        {"HIBIKI_ASR_PORT": "0"},
        {"HIBIKI_ASR_VAD__THRESHOLD": "1.5"},
        {"HIBIKI_ASR_DOWNLOAD_THREADS": "99"},
        {"HIBIKI_ASR_NOT_A_SETTING": "x"},
        {"HIBIKI_ASR_CHUNK_TARGET_S": "45"},
    ],
)
def test_invalid_settings_are_rejected(env) -> None:
    with pytest.raises(ValueError):
        load(env=env)


def test_a_broken_config_file_names_the_file(tmp_path: Path) -> None:
    config = tmp_path / "c.toml"
    config.write_text("port = [")
    with pytest.raises(ValueError, match=r"c\.toml: invalid TOML"):
        load(path=config)


def test_listening_beyond_loopback_requires_a_token() -> None:
    load(overrides={"host": "127.0.0.1"}).validate_for_serving()
    load(overrides={"host": "localhost"}).validate_for_serving()
    with pytest.raises(ValueError, match="without a token"):
        load(overrides={"host": "0.0.0.0"}).validate_for_serving()
    load(overrides={"host": "0.0.0.0", "token": "s3cret"}).validate_for_serving()


def test_default_directories_per_platform() -> None:
    env = {
        "HOME": "/h",
        "APPDATA": "C:/Users/u/AppData/Roaming",
        "LOCALAPPDATA": "C:/Users/u/AppData/Local",
        "XDG_CONFIG_HOME": "/xdg/c",
        "XDG_DATA_HOME": "/xdg/d",
    }
    assert default_config_dir(env, "linux") == Path("/xdg/c/hibiki-asr")
    assert default_data_dir(env, "linux") == Path("/xdg/d/hibiki-asr")
    assert default_config_dir(env, "win32") == Path("C:/Users/u/AppData/Roaming/hibiki-asr")
    assert default_data_dir(env, "win32") == Path("C:/Users/u/AppData/Local/hibiki-asr")
    assert "Application Support" in str(default_data_dir(env, "darwin"))


def test_config_file_location_can_be_overridden() -> None:
    assert config_file_path({"HIBIKI_ASR_CONFIG": "/etc/asr.toml"}) == Path("/etc/asr.toml")
    assert config_file_path({"XDG_CONFIG_HOME": "/x"}).name == "hibiki-asr.toml"


# --- editing the config file ------------------------------------------------------------------------


def test_set_writes_typed_values_and_keeps_the_rest(tmp_path: Path) -> None:
    path = tmp_path / "conf" / "hibiki-asr.toml"
    write_config_value(path, "device", "cpu")
    write_config_value(path, "vad.threshold", "0.4")
    write_config_value(path, "download_threads", "8")
    write_config_value(path, "hf_endpoint", "https://hf-mirror.com")
    write_config_value(path, "allow_cpu_fallback", "false")

    text = path.read_text()
    assert (
        'device = "cpu"' in text and "download_threads = 8" in text and "allow_cpu_fallback = false" in text
    )
    assert "[vad]\nthreshold = 0.4" in text
    s = load(path=path)
    assert (s.device, s.vad.threshold, s.download_threads, s.hf_endpoint, s.allow_cpu_fallback) == (
        "cpu",
        0.4,
        8,
        "https://hf-mirror.com",
        False,
    )


def test_set_rejects_bad_input_without_touching_the_file(tmp_path: Path) -> None:
    path = tmp_path / "hibiki-asr.toml"
    write_config_value(path, "device", "cpu")
    before = path.read_text()
    for key, value in [("device", "tpu"), ("no_such_key", "1"), ("vad.threshold", "9"), ("vad.nope", "1")]:
        with pytest.raises(ValueError):
            write_config_value(path, key, value)
    assert path.read_text() == before


def test_generation_values_are_parsed_as_json(tmp_path: Path) -> None:
    path = tmp_path / "hibiki-asr.toml"
    write_config_value(path, "generation.beam_size", "5")
    write_config_value(path, "generation.temperature", "[0.0, 0.2]")
    write_config_value(path, "generation.initial_prompt", "こんにちは")
    s = load(path=path)
    assert s.generation == {"beam_size": 5, "temperature": [0.0, 0.2], "initial_prompt": "こんにちは"}


# --- persistent runtime settings --------------------------------------------------------------------


def test_save_runtime_settings_excludes_secrets_and_infra(tmp_path: Path) -> None:
    full = Settings(data_dir=tmp_path, host="0.0.0.0", port=9001, token="secret", hf_token="hf", device="cpu")
    written = save_runtime_settings(tmp_path, full)
    assert written == runtime_settings_path(tmp_path)
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert set(payload) == set(RuntimeSettings.model_fields)
    for forbidden in ("token", "hf_token", "host", "port", "data_dir", "models_dir"):
        assert forbidden not in payload
    assert payload["device"] == "cpu"


def test_runtime_settings_file_precedence_over_toml_and_env(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    config = tmp_path / "hibiki-asr.toml"
    config.write_text(
        f'data_dir = "{data_dir.as_posix()}"\n'
        "port = 9001\n"
        'device = "cpu"\n'
        "[vad]\n"
        "threshold = 0.3\n"
        "speech_pad_ms = 50\n"
        "[generation]\n"
        "beam_size = 5\n",
        encoding="utf-8",
    )
    runtime_settings_path(data_dir).parent.mkdir(parents=True, exist_ok=True)
    runtime_settings_path(data_dir).write_text(
        json.dumps({"device": "auto", "vad": {"threshold": 0.45}, "generation": {}}),
        encoding="utf-8",
    )

    s = load_settings(
        env={"HIBIKI_ASR_DEVICE": "cuda", "HIBIKI_ASR_TOKEN": "tok"},
        overrides={"port": 9100},
        config_path=config,
    )
    assert s.device == "auto"  # runtime-settings.json beats TOML + env
    assert (s.vad.threshold, s.vad.speech_pad_ms) == (0.45, 50)  # deep-merged with TOML
    assert s.generation == {}  # cleared map in runtime-settings.json replaces TOML generation
    assert (s.port, s.token, s.data_dir) == (9100, "tok", data_dir)


@pytest.mark.parametrize(
    "content",
    [
        "{not valid json",
        "[1, 2, 3]",
        json.dumps({"token": "hijack"}),
        json.dumps({"host": "0.0.0.0"}),
        json.dumps({"data_dir": "/tmp/elsewhere"}),
        json.dumps({"unknown_field": True}),
        json.dumps({"vad": {"threshold": 9.0}}),
    ],
)
def test_invalid_or_non_runtime_settings_file_raises_naming_path(tmp_path: Path, content: str) -> None:
    data_dir = tmp_path / "data"
    rt_path = runtime_settings_path(data_dir)
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    rt_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="runtime-settings\\.json"):
        load_settings(env={"HIBIKI_ASR_DATA_DIR": str(data_dir)}, config_path=NO_FILE)


def test_sync_runtime_setting_updates_only_existing_file_and_runtime_keys(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    config = tmp_path / "hibiki-asr.toml"
    validated = write_config_value(config, "device", "cpu")
    assert sync_runtime_setting(data_dir, "device", validated) is False
    assert not runtime_settings_path(data_dir).exists()

    save_runtime_settings(data_dir, RuntimeSettings(device="auto"))
    validated = write_config_value(config, "device", "cuda")
    assert sync_runtime_setting(data_dir, "device", validated) is True
    assert load_settings(env={"HIBIKI_ASR_DATA_DIR": str(data_dir)}, config_path=config).device == "cuda"

    validated = write_config_value(config, "hf_endpoint", "https://hf-mirror.com")
    assert sync_runtime_setting(data_dir, "hf_endpoint", validated) is False
    assert "hf_endpoint" not in json.loads(runtime_settings_path(data_dir).read_text(encoding="utf-8"))


def test_decode_defaults_and_bounds():
    assert Settings(device="mlx").max_parallel_jobs == 1
    assert Settings(device="cuda").max_parallel_jobs == 4
    assert Settings().decode_batch_size == "auto"
    for size in (0, 33):
        with pytest.raises(ValueError):
            Settings(decode_batch_size=size)
    with pytest.raises(ValueError):
        Settings(generation={"temperature": [0.0, 0.7]})
