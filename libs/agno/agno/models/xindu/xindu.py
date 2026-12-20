from dataclasses import dataclass, field
from os import getenv
from typing import Any, Dict, Optional

from agno.exceptions import ModelAuthenticationError
from agno.models.openai.like import OpenAILike


@dataclass
class Xindu(OpenAILike):
    """
    A class for interacting with Xindu, an OpenAI-compatible inference gateway.

    For more information, see: https://xindu.xyz/docs

    Attributes:
        id (str): The id of the Xindu model to use. Default is "gpt-5.4-mini".
        name (str): The name of this chat model instance. Default is "Xindu".
        provider (str): The provider of the model. Default is "Xindu".
        api_key (Optional[str]): The API key to authorize requests to Xindu.
        base_url (str): The base URL to which requests are sent.
            Defaults to "https://xindu.xyz/v1".
    """

    id: str = "gpt-5.4-mini"
    name: str = "Xindu"
    provider: str = "Xindu"
    api_key: Optional[str] = field(default_factory=lambda: getenv("XINDU_API_KEY"))
    base_url: str = "https://xindu.xyz/v1"

    def _get_client_params(self) -> Dict[str, Any]:
        """
        Returns client parameters for API requests, checking for XINDU_API_KEY.

        Returns:
            Dict[str, Any]: A dictionary of client parameters for API requests.

        Raises:
            ModelAuthenticationError: If XINDU_API_KEY is missing or whitespace-only.
        """
        api_key = self.api_key.strip() if isinstance(self.api_key, str) else self.api_key
        if not api_key:
            env_key = getenv("XINDU_API_KEY")
            api_key = env_key.strip() if isinstance(env_key, str) else None
        if not api_key:
            raise ModelAuthenticationError(
                message="XINDU_API_KEY not set. Please set the XINDU_API_KEY environment variable.",
                model_name=self.name,
            )
        self.api_key = api_key
        return super()._get_client_params()
