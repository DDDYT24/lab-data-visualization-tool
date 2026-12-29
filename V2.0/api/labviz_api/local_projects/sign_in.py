"""Codes, sessions and the limits on asking for them."""

from __future__ import annotations

import sqlite3
from typing import Any
from uuid import uuid4

from labviz_api.local_schema import connect
from labviz_api.rate_limits import AuthRateLimitUnavailable, auth_bucket_specs, fixed_window

from .rows import (
    iso_at,
    iso_now,
    utc_now,
)
from .store import LocalStore


class LocalSignIn(LocalStore):
    def allow_auth_request(
        self,
        *,
        client_key: str,
        email: str,
        client_limit: int = 30,
        email_limit: int = 10,
        window_seconds: int = 3_600,
    ) -> bool:
        specs = auth_bucket_specs(
            client_key=client_key,
            email=email,
            client_limit=client_limit,
            email_limit=email_limit,
            window_seconds=window_seconds,
        )
        now_value = utc_now()
        window_started_at, expires_at = fixed_window(now_value, window_seconds)
        now = iso_at(now_value)
        window_start = iso_at(window_started_at)
        window_end = iso_at(expires_at)
        try:
            with connect(self.database_path) as connection:
                connection.execute("BEGIN IMMEDIATE")
                for scope, identity_key, _limit in specs:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO auth_rate_limit_buckets (
                            id, scope, identity_key, window_started_at,
                            expires_at, request_count, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 0, ?)
                        """,
                        (uuid4().hex, scope, identity_key, window_start, window_end, now),
                    )
                buckets = [
                    connection.execute(
                        """
                        SELECT request_count FROM auth_rate_limit_buckets
                        WHERE scope = ? AND identity_key = ? AND window_started_at = ?
                        """,
                        (scope, identity_key, window_start),
                    ).fetchone()
                    for scope, identity_key, _limit in specs
                ]
                if any(
                    bucket is None or int(bucket["request_count"]) >= limit
                    for bucket, (_scope, _identity_key, limit) in zip(buckets, specs, strict=True)
                ):
                    connection.rollback()
                    return False
                for scope, identity_key, _limit in specs:
                    connection.execute(
                        """
                        UPDATE auth_rate_limit_buckets
                        SET request_count = request_count + 1, updated_at = ?
                        WHERE scope = ? AND identity_key = ? AND window_started_at = ?
                        """,
                        (now, scope, identity_key, window_start),
                    )
                connection.execute(
                    """
                    INSERT INTO auth_requests (client_key, email, requested_at)
                    VALUES (?, ?, ?)
                    """,
                    (client_key, email, now),
                )
            return True
        except sqlite3.Error as exc:
            raise AuthRateLimitUnavailable("Authentication rate limiting is unavailable.") from exc

    def latest_auth_challenge(self, email: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT * FROM auth_challenges
                WHERE email = ? ORDER BY created_at DESC LIMIT 1
                """,
                (email,),
            ).fetchone()
        return dict(row) if row else None

    def create_auth_challenge(
        self,
        *,
        challenge_id: str,
        email: str,
        salt: str,
        code_digest: str,
        expires_at: str,
        resend_at: str,
    ) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO auth_challenges (
                    id, email, salt, code_digest, expires_at, resend_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    challenge_id,
                    email,
                    salt,
                    code_digest,
                    expires_at,
                    resend_at,
                    iso_now(),
                ),
            )

    def get_auth_challenge(self, challenge_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM auth_challenges WHERE id = ?", (challenge_id,)
            ).fetchone()
        return dict(row) if row else None

    def increment_auth_challenge_attempts(self, challenge_id: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                UPDATE auth_challenges
                SET failed_attempts = failed_attempts + 1
                WHERE id = ?
                """,
                (challenge_id,),
            )

    def delete_auth_challenge(self, challenge_id: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute("DELETE FROM auth_challenges WHERE id = ?", (challenge_id,))

    def create_auth_session(
        self,
        *,
        token_digest: str,
        user_id: str,
        email: str,
        expires_at: str,
    ) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO auth_sessions (
                    token_digest, user_id, email, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (token_digest, user_id, email, expires_at, iso_now()),
            )

    def get_auth_session(self, token_digest: str) -> dict[str, Any] | None:
        self.cleanup_expired(collect_orphans=False)
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM auth_sessions WHERE token_digest = ?", (token_digest,)
            ).fetchone()
        return dict(row) if row else None

    def delete_auth_session(self, token_digest: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute("DELETE FROM auth_sessions WHERE token_digest = ?", (token_digest,))
