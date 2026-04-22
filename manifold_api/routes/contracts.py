"""Contract-centric API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from manifold_common.models import ContractClean as ContractCleanModel
from manifold_common.schemas.contracts_s import ContractClean as ContractCleanTable

from ..db import get_session
from ..security import require_api_key

router = APIRouter(
    prefix="/contracts",
    tags=["contracts"],
    dependencies=[Depends(require_api_key)],
)


@router.get(
    "/{contract_id}",
    response_model=ContractCleanModel,
    summary="Fetch metadata for a contract",
)
def get_contract(
    contract_id: str,
    session: Session = Depends(get_session),
) -> ContractCleanModel:
    """Return the cleaned contract metadata for the provided ID."""
    record = session.get(ContractCleanTable, contract_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Contract '{contract_id}' was not found.",
        )
    return ContractCleanModel.model_validate(record, from_attributes=True)
