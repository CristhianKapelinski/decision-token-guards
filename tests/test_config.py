from pathlib import Path

from dtguards.config import Settings


def test_defaults_when_environment_is_empty():
    settings = Settings.from_env({})
    assert settings.work_dir == Path("runs")
    assert settings.threshold == 0.5
    assert settings.max_error_rate == 0.02
    assert settings.min_label_mass == 0.5
    assert settings.full_output_sample == 300
    assert settings.hf_token is None
    assert settings.api_key_file is None
    assert settings.hosted_decisions_url == "https://openrouter.ai/api/alpha/decisions"


def test_environment_overrides_every_kind_of_value():
    settings = Settings.from_env(
        {
            "DTG_WORK_DIR": "/data/work",
            "DTG_THRESHOLD": "0.4",
            "DTG_DOWNLOAD_THREADS": "4",
            "DTG_HF_ENDPOINT": "http://localhost:9/",
            "DTG_ROUTER_BASE_URL": "http://router.local/api/",
            "DTG_API_KEY_FILE": "/secrets/key.txt",
            "HF_TOKEN": "token-value",
        }
    )
    assert settings.work_dir == Path("/data/work")
    assert settings.threshold == 0.4
    assert settings.download_threads == 4
    assert settings.hf_endpoint == "http://localhost:9"
    assert settings.hosted_decisions_url == "http://router.local/api/alpha/decisions"
    assert settings.api_key_file == Path("/secrets/key.txt")
    assert settings.hf_token == "token-value"


def test_conversion_tools_default_to_the_image_and_can_be_replaced():
    defaults = Settings.from_env({})
    assert defaults.convert_python is None
    assert (defaults.convert_script, defaults.quantize_bin) == ("/app/convert_hf_to_gguf.py", "/app/llama-quantize")
    custom = Settings.from_env(
        {
            "DTG_CONVERT_PYTHON": "/opt/run-python.sh",
            "DTG_CONVERT_SCRIPT": "/opt/convert.py",
            "DTG_QUANTIZE_BIN": "/q.sh",
        }
    )
    assert (custom.convert_python, custom.convert_script, custom.quantize_bin) == (
        "/opt/run-python.sh",
        "/opt/convert.py",
        "/q.sh",
    )
    assert Settings.from_env({"DTG_CONVERT_PYTHON": ""}).convert_python is None


def test_weight_check_settings_have_defaults_and_can_be_overridden():
    defaults = Settings.from_env({})
    assert defaults.gguf_py == "/app/gguf-py" and defaults.max_weight == 1e6
    custom = Settings.from_env({"DTG_GGUF_PY": "/opt/llama/gguf-py", "DTG_MAX_WEIGHT": "1000"})
    assert custom.gguf_py == "/opt/llama/gguf-py" and custom.max_weight == 1000.0


def test_config_dir_override_and_default_exist():
    assert Settings.from_env({"DTG_CONFIG_DIR": "/elsewhere"}).config_dir == Path("/elsewhere")
    assert Settings.from_env({}).config_dir.name == "configs"
