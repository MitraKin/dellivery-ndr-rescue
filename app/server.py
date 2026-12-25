"""Starts the web server the way the container does: python -m app.server.

Importing this module starts nothing. Only running it as a program starts the server.
"""

import os

import uvicorn

from app.main import create_app


def main() -> None:
    """Serve the app on the port Google gives us, or 8080 when run on the laptop."""
    port = int(os.environ.get("PORT", "8080"))
    # Trusting the proxy's headers from any address is safe here: Google's proxy ends https
    # before the container, and nothing else can reach the container. Without this the login
    # cookie would not be marked secure.
    # The access log is off because its lines would hold our private chat links.
    uvicorn.run(
        create_app(),
        host="0.0.0.0",
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        access_log=False,
    )


if __name__ == "__main__":
    main()
