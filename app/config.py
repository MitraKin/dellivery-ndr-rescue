"""Settings, read from environment variables and a .env file."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All app settings. Secrets and the database URL have no default and cannot be blank."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    tms_base_url: str = "https://d2fx6o52qv8n2b.cloudfront.net"
    tms_api_key: SecretStr = Field(min_length=1)
    # The URL can contain a password, so keep it out of repr.
    database_url: str = Field(min_length=1, repr=False)
    app_secret: SecretStr = Field(min_length=1)
    cron_secret: SecretStr = Field(min_length=1)
    webhook_secret: SecretStr = Field(min_length=1)
    tms_timeout_seconds: float = 10
    write_budget_seconds: float = 45
    desk_alert_seconds: float = 900

    # Optional, so that the app and the Day 1 tests still start without an AI key.
    cmd_api_key: SecretStr | None = None
    cmd_model: str = "claude-haiku-5-5"
    cmd_base_url: str = "https://api.commandcode.ai/provider/v1"
    ai_timeout_seconds: float = 10
    turn_budget_seconds: float = 45
    eval_hooks_enabled: bool = False
    # An invented address until we have the real desk address.
    desk_contact: str = "support@example.com"
    # Without a password there is no ops console.
    console_password: SecretStr | None = None
    # How old a failed delivery may be to get a chat by itself. 0 means off.
    auto_start_hours: int = Field(default=0, ge=0)
    # How long a customer may stay silent before the one reminder, and before the desk gets the chat.
    reminder_minutes: int = Field(default=60, gt=0)
    desk_minutes: int = Field(default=120, gt=0)
    # Where the brand files are. Empty means config/brands next to the app folder.
    brands_folder: Path | None = None
