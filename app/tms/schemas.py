"""Pydantic models for TMS data."""

from pydantic import AwareDatetime, BaseModel, ConfigDict


class Customer(BaseModel):
    """The customer on an NDR. Extra fields from the TMS are ignored."""

    model_config = ConfigDict(extra="ignore")

    name: str
    phone: str
    preferred_language: str | None = None


class Address(BaseModel):
    """A delivery address as the TMS reports it."""

    model_config = ConfigDict(extra="ignore")

    line1: str
    landmark: str | None = None
    city: str
    pincode: str


class NdrEvent(BaseModel):
    """One non-delivery report (NDR) from the TMS."""

    model_config = ConfigDict(extra="ignore")

    ndr_id: str
    awb: str
    brand: str
    reason_code: str
    courier_remark: str | None = None
    attempt_no: int
    attempted_at: AwareDatetime
    payment_mode: str
    cod_amount: int
    customer: Customer
    address: Address
    # "open" while the NDR still needs action, "closed" once it has been resolved.
    status: str = "open"


class NextAttempt(BaseModel):
    """A booked re-attempt: date as YYYY-MM-DD text, and a slot name."""

    model_config = ConfigDict(extra="ignore")

    date: str
    slot: str


class Shipment(BaseModel):
    """The state of a shipment after a read or a write."""

    model_config = ConfigDict(extra="ignore")

    awb: str
    status: str
    next_attempt: NextAttempt | None = None
    address: Address
    payment_mode: str
    payment_link: str | None = None
    opted_out: bool


class PincodeInfo(BaseModel):
    """Result of a pincode check. Both flags must be true before we use the pincode."""

    model_config = ConfigDict(extra="ignore")

    pincode: str
    valid: bool
    serviceable: bool


class NdrPage(BaseModel):
    """One page of NDRs. A page holds at most 50 events."""

    model_config = ConfigDict(extra="ignore")

    data: list[NdrEvent]
    total: int
    next_page: int | None = None
    skipped: int = 0
