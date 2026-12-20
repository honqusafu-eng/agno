import os
from unittest.mock import patch

import pytest

from agno.exceptions import ModelAuthenticationError
from agno.models.utils import get_model, get_model_from_dict
from agno.models.xindu import Xindu


def test_xindu_default_values():
    model = Xindu(api_key="test-api-key")
    assert model.id == "gpt-5.4-mini"
    assert model.name == "Xindu"
    assert model.provider == "Xindu"
    assert model.base_url == "https://xindu.xyz/v1"


def test_xindu_initialization_with_api_key():
    model = Xindu(id="gpt-5.4-mini", api_key="test-api-key")
    assert model.id == "gpt-5.4-mini"
    assert model.api_key == "test-api-key"
    assert model.base_url == "https://xindu.xyz/v1"


def test_xindu_initialization_with_env_api_key():
    with patch.dict(os.environ, {"XINDU_API_KEY": "env-api-key"}, clear=True):
        model = Xindu()
        assert model.api_key == "env-api-key"


def test_xindu_initialization_without_api_key():
    with patch.dict(os.environ, {}, clear=True):
        model = Xindu()
        with pytest.raises(ModelAuthenticationError):
            model._get_client_params()


def test_xindu_whitespace_only_api_key_raises():
    with patch.dict(os.environ, {}, clear=True):
        model = Xindu(api_key="   ")
        with pytest.raises(ModelAuthenticationError):
            model._get_client_params()


def test_xindu_whitespace_only_env_api_key_raises():
    with patch.dict(os.environ, {"XINDU_API_KEY": " \t\n "}, clear=True):
        model = Xindu()
        with pytest.raises(ModelAuthenticationError):
            model._get_client_params()


def test_xindu_trims_api_key_whitespace():
    with patch.dict(os.environ, {"XINDU_API_KEY": "  env-trimmed-key  "}, clear=True):
        model = Xindu()
        client_params = model._get_client_params()
        assert client_params["api_key"] == "env-trimmed-key"
        assert model.api_key == "env-trimmed-key"


def test_xindu_client_params():
    model = Xindu(id="gpt-5.4-mini", api_key="  test-api-key  ")
    client_params = model._get_client_params()
    assert client_params["api_key"] == "test-api-key"
    assert client_params["base_url"] == "https://xindu.xyz/v1"


def test_xindu_resolves_from_string_syntax():
    model = get_model("xindu:gpt-5.4-mini")
    assert isinstance(model, Xindu)
    assert model.id == "gpt-5.4-mini"


def test_xindu_round_trips_through_dict():
    model = Xindu(id="gpt-5.4-mini", api_key="test-api-key")
    rebuilt = get_model_from_dict(model.to_dict())
    assert isinstance(rebuilt, Xindu)
    assert rebuilt.id == "gpt-5.4-mini"
