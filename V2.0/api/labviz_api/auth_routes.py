"""Signing in by a code sent to an address, and signing out."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Cookie, Request, Response

from .auth import AuthError
from .client_identity import ClientIdentityError
from .http_access import (
    API_PREFIX,
    SESSION_COOKIE,
    ApiProblem,
    Auth,
    AuthStore,
    CurrentSettings,
    OptionalUser,
)
from .models import (
    AuthenticatedUser,
    AuthState,
    RequestEmailCode,
    RequestEmailCodeResponse,
    VerifyEmailCode,
    VerifyEmailCodeResponse,
)
from .rate_limits import AuthRateLimitUnavailable

LOGGER = logging.getLogger(__name__)
router = APIRouter()


@router.post(f"{API_PREFIX}/auth/email-code", response_model=RequestEmailCodeResponse)
def request_email_code(
    body: RequestEmailCode,
    request: Request,
    auth: Auth,
    settings: CurrentSettings,
    repository: AuthStore,
) -> RequestEmailCodeResponse:
    email = str(body.email).strip().lower()
    try:
        client_key = request.app.state.client_identity.resolve_request(request)
    except ClientIdentityError as exc:
        raise ApiProblem(
            400,
            "invalid-client-identity",
            "The request network path could not be verified.",
        ) from exc
    try:
        allowed = repository.allow_auth_request(
            client_key=client_key,
            email=email,
            client_limit=settings.auth_client_request_limit,
            email_limit=settings.auth_email_request_limit,
            window_seconds=settings.auth_rate_limit_window_seconds,
        )
    except AuthRateLimitUnavailable as exc:
        raise ApiProblem(503, exc.code, str(exc)) from exc
    if not allowed:
        LOGGER.warning("authentication-request-rate-limited")
        raise ApiProblem(
            429,
            "email-rate-limited",
            "Too many verification requests. Try again later.",
        )
    try:
        challenge_id, expires_seconds, resend_seconds = auth.request_code(email)
    except AuthError:
        raise
    except Exception as exc:
        LOGGER.warning(
            "authentication-code-delivery-failed error_type=%s",
            type(exc).__name__,
        )
        raise ApiProblem(
            503,
            "email-delivery-failed",
            "The verification email could not be sent. Try again later.",
        ) from exc
    return RequestEmailCodeResponse(
        challenge_id=challenge_id,
        expires_in_seconds=expires_seconds,
        resend_after_seconds=resend_seconds,
        delivery_mode=auth.delivery_mode,
    )


@router.post(
    f"{API_PREFIX}/auth/email-code/verify",
    response_model=VerifyEmailCodeResponse,
)
def verify_email_code(
    body: VerifyEmailCode,
    response: Response,
    auth: Auth,
    settings: CurrentSettings,
) -> VerifyEmailCodeResponse:
    user, token = auth.verify_code(body.challenge_id, body.code)
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )
    return VerifyEmailCodeResponse(authenticated=True, user=AuthenticatedUser.model_validate(user))


@router.get(f"{API_PREFIX}/auth/me", response_model=AuthState)
def get_current_user(
    user: OptionalUser,
) -> AuthState:
    return AuthState(
        authenticated=user is not None,
        user=AuthenticatedUser.model_validate(user) if user else None,
    )


@router.post(f"{API_PREFIX}/auth/logout", response_model=AuthState)
def logout(
    response: Response,
    auth: Auth,
    settings: CurrentSettings,
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE),
) -> AuthState:
    auth.logout(session_token)
    response.delete_cookie(
        key=SESSION_COOKIE,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite="lax",
    )
    return AuthState(authenticated=False, user=None)
