"""Eval hooks: the two endpoints the organisers' tests call. Only on when EVAL_HOOKS_ENABLED is true."""

from fastapi import APIRouter

router = APIRouter()
