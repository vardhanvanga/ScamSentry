"""
Ledger REST API — Accounts, Transactions, Balance & Actions
============================================================
Provides CRUD endpoints for the in-memory CentralSwitchBankLedger
so the React frontend can manage state via HTTP instead of Python imports.
"""
import time
import random
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/ledger", tags=["ledger"])

# ── In-Memory Singleton Ledger ────────────────────────────────────────────────
DEFAULT_ACCOUNTS = [
    {"id":"ACC_101","name":"FreshMart Hypermarket","phone":"9876543210","upi":"freshmart.groceries@icici","account_num":"100293847101","bank":"ICICI Bank (IFSC: ICIC0001002)","balance":450000.0,"type":"Verified Standard Merchant Account","regulatory_status":"Clean (Zero Consumer Complaints)","preset_key":"Normal Grocery / Merchant Payment","base_node_idx":168901,"kyc_status":"KYC Verified (Tier 3 Institutional)","statement":[{"date":"2026-09-29 09:15","desc":"POS Terminal Settlement","ref":"TX_992104","cr_dr":"CR","amount":1450.0,"closing":450000.0},{"date":"2026-09-28 18:30","desc":"UPI Merchant Checkout","ref":"TX_881923","cr_dr":"CR","amount":3200.0,"closing":448550.0}]},
    {"id":"ACC_102","name":"Apex Digital Liquidity Services Ltd","phone":"9845123456","upi":"mule.layer1.escrow@ybl","account_num":"209384758192","bank":"YES Bank (IFSC: YESB0002093)","balance":1200.0,"type":"Flagged Account (Repeated High-Velocity Layering Inquiries)","regulatory_status":"Flagged / Under Active Surveillance","preset_key":"Multi-Hop Mule Layering","base_node_idx":136285,"kyc_status":"Partial KYC (Flagged Device Identifier)","statement":[{"date":"2026-09-29 11:02","desc":"Rapid Inbound Dispersal","ref":"TX_661920","cr_dr":"CR","amount":85000.0,"closing":86200.0},{"date":"2026-09-29 11:03","desc":"Immediate Outbound Forward to Layer 2","ref":"TX_661921","cr_dr":"DR","amount":84200.0,"closing":2000.0}]},
    {"id":"ACC_103","name":"FinTech Global Pay Solutions Ltd","phone":"9712345678","upi":"crypto.wash.ring.nodeA@paytm","account_num":"301928475610","bank":"Paytm Payments Bank (IFSC: PYTM0123456)","balance":185000.0,"type":"Flagged Account (Previous Scam Incident Report #AML-2026-089)","regulatory_status":"High-Risk Flagged (4 Consumer Complaints Recorded)","preset_key":"Circular Wash Smurfing","base_node_idx":136439,"kyc_status":"Compromised Shell Entity (High Risk)","statement":[{"date":"2026-09-29 14:22","desc":"Circular Closed-Loop Settlement from Node C","ref":"TX_441092","cr_dr":"CR","amount":93000.0,"closing":185000.0}]},
    {"id":"ACC_104","name":"QuickPay Escrow Settlement LLP","phone":"9923456789","upi":"fanout.splitter.hub@axis","account_num":"409182736451","bank":"Axis Bank (IFSC: UTIB0004091)","balance":34000.0,"type":"Flagged Account (Excessive Fan-In Velocity & Dispersal Signals)","regulatory_status":"Flagged / Monitored Splitter Hub","preset_key":"Rapid Fan-Out Aggregation","base_node_idx":136279,"kyc_status":"Flagged Fan-in Ratio (>12 counterparties/hr)","statement":[{"date":"2026-09-29 16:05","desc":"Inbound Aggregation from Victim","ref":"TX_220914","cr_dr":"CR","amount":68000.0,"closing":102000.0}]},
    {"id":"ACC_105","name":"Aarav Sharma","phone":"9811223344","upi":"aarav.sharma@sbi","account_num":"509182736412","bank":"State Bank of India (IFSC: SBIN0005091)","balance":28400.0,"type":"Verified Standard Retail Individual Account","regulatory_status":"Clean (Regular P2P Personal History)","preset_key":"Normal Grocery / Merchant Payment","base_node_idx":168901,"kyc_status":"KYC Verified (Individual Resident)","statement":[{"date":"2026-09-28 12:30","desc":"Dinner Split Reimbursement","ref":"TX_110912","cr_dr":"CR","amount":850.0,"closing":28400.0}]},
]

class _Ledger:
    def __init__(self):
        self.accounts: List[Dict[str,Any]] = [dict(a) for a in DEFAULT_ACCOUNTS]
        self.transactions: List[Dict[str,Any]] = []
        self.blacklist: List[Dict[str,Any]] = []
        self.sender_balance: float = 145000.0
        self.sender_status: str = "Active"

    def find_account(self, identifier: str):
        q = identifier.strip().lower()
        for a in self.accounts:
            if q in (a["phone"].lower(), a["upi"].lower(), a["account_num"].lower()) or q in a["name"].lower():
                return a
        return None

_ledger = _Ledger()

def get_ledger() -> _Ledger:
    return _ledger

# ── Schemas ───────────────────────────────────────────────────────────────────
class AccountCreate(BaseModel):
    name: str
    phone: str
    upi: Optional[str] = None
    bank: Optional[str] = None
    account_num: Optional[str] = None
    type: str = "Verified Standard Retail Individual Account"

class TransactRequest(BaseModel):
    recipient: str = Field(..., description="Phone, UPI, or account number")
    amount: float = Field(..., gt=0)
    pin: Optional[str] = None

class ActionRequest(BaseModel):
    tx_id: str
    action: str = Field(..., pattern="^(APPROVE|STEP_UP_MFA|FLAG_HIGH_RISK)$")

class BalanceRequest(BaseModel):
    pin: str

# ── Endpoints ─────────────────────────────────────────────────────────────────
@router.get("/accounts")
def list_accounts():
    return [
        {k: v for k, v in a.items() if k != "statement"}
        for a in _ledger.accounts
    ]

@router.get("/accounts/{acc_id}")
def get_account(acc_id: str):
    acc = next((a for a in _ledger.accounts if a["id"] == acc_id), None)
    if not acc:
        raise HTTPException(404, "Account not found")
    return acc

@router.post("/accounts")
def create_account(payload: AccountCreate):
    preset = "Normal Grocery / Merchant Payment"
    node = 168901
    if "Layering" in payload.type:
        preset = "Multi-Hop Mule Layering"
        node = 136285
    elif "089" in payload.type:
        preset = "Circular Wash Smurfing"
        node = 136439
    elif "Fan-In" in payload.type:
        preset = "Rapid Fan-Out Aggregation"
        node = 136279

    entry = {
        "id": f"ACC_{random.randint(200,999)}",
        "name": payload.name,
        "phone": payload.phone,
        "upi": payload.upi or f"{payload.name.lower().replace(' ','')}@oksentry",
        "account_num": payload.account_num or str(random.randint(100000000000,999999999999)),
        "bank": payload.bank or "HDFC Premier Banking",
        "balance": 50000.0,
        "type": payload.type,
        "regulatory_status": "Flagged / Under Active Review" if "Flagged" in payload.type else "Clean",
        "preset_key": preset,
        "base_node_idx": node,
        "kyc_status": "KYC Verified (Individual)" if "Standard" in payload.type else "Flagged Profile",
        "statement": [{"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "desc": "Initial Ledger Opening", "ref": f"TX_{random.randint(100000,999999)}", "cr_dr": "CR", "amount": 50000.0, "closing": 50000.0}],
    }
    _ledger.accounts.append(entry)
    return {"status": "created", "account": {k: v for k, v in entry.items() if k != "statement"}}

@router.delete("/accounts/{acc_id}")
def delete_account(acc_id: str):
    _ledger.accounts = [a for a in _ledger.accounts if a["id"] != acc_id]
    return {"status": "deleted"}

@router.get("/transactions")
def list_transactions(filter: Optional[str] = None):
    txs = _ledger.transactions
    if filter and filter != "ALL":
        txs = [t for t in txs if t.get("action") == filter]
    return txs

@router.post("/transact")
def execute_transaction(payload: TransactRequest):
    """Execute a customer payment — calls the ML pipeline and updates the ledger."""
    if _ledger.sender_status != "Active":
        raise HTTPException(403, "Account is frozen. Outgoing transactions suspended.")
    if payload.amount > _ledger.sender_balance:
        raise HTTPException(400, "Insufficient balance.")

    matched = _ledger.find_account(payload.recipient)
    is_new = matched is None and len(payload.recipient.strip()) > 0

    # Determine node index for ML inference
    if matched:
        node_idx = matched["base_node_idx"]
    else:
        node_idx = 168901  # default clean node

    # Call ML pipeline
    from backend.app.main import streaming_pipeline
    risk_score = 0.12
    tier = "LOW_RISK"
    action = "APPROVE"
    reasons = ["Transaction pattern conforms to regular baseline"]
    latency = 0.0
    tx_id = f"TX_{int(time.time()*1000) % 99999999}"

    if streaming_pipeline:
        try:
            resp = streaming_pipeline.process_incoming_transaction(node_idx)
            risk_score = float(resp.risk_score)
            tier = resp.risk_tier
            action = resp.recommended_action
            reasons = list(resp.reason_codes)
            latency = float(resp.latency_ms)
            tx_id = resp.tx_id
        except Exception as e:
            logger.warning(f"Pipeline error: {e}")

    decision_map = {"APPROVE": "CLEARED", "STEP_UP_MFA": "WARNED", "FLAG_HIGH_RISK": "STOPPED"}
    decision = decision_map.get(action, "CLEARED")
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    dest_name = matched["name"] if matched else f"Payee (+91 {payload.recipient})"

    tx_rec = {
        "timestamp": ts, "tx_id": tx_id,
        "source": "Vardhan (#104293)",
        "destination": matched["upi"] if matched else payload.recipient,
        "dest_name": dest_name,
        "amount": payload.amount,
        "risk_score": risk_score, "risk_pct": round(risk_score*100, 1),
        "risk_tier": tier, "action": action, "decision": decision,
        "latency_ms": round(latency, 2), "sla_ok": latency < 100.0,
        "reasons": reasons,
        "is_new_payee": is_new,
    }
    _ledger.transactions.insert(0, tx_rec)

    if action == "APPROVE":
        _ledger.sender_balance -= payload.amount
    elif action == "FLAG_HIGH_RISK":
        _ledger.sender_status = "Frozen"
        _ledger.blacklist.append({"tx_id": tx_id, "account": tx_rec["destination"], "risk_score": risk_score, "timestamp": ts, "reason": "Security triage violation"})

    return tx_rec

@router.post("/balance")
def check_balance(payload: BalanceRequest):
    if payload.pin != "123456":
        raise HTTPException(401, "Incorrect UPI PIN")
    return {"balance": _ledger.sender_balance, "status": _ledger.sender_status}

@router.get("/sender")
def get_sender():
    return {"balance": _ledger.sender_balance, "status": _ledger.sender_status}

@router.post("/action")
def force_action(payload: ActionRequest):
    tier_map = {"APPROVE": "LOW_RISK", "STEP_UP_MFA": "MEDIUM_RISK", "FLAG_HIGH_RISK": "HIGH_RISK"}
    for t in _ledger.transactions:
        if t["tx_id"] == payload.tx_id:
            t["action"] = payload.action
            t["decision"] = {"APPROVE":"CLEARED","STEP_UP_MFA":"WARNED","FLAG_HIGH_RISK":"STOPPED"}.get(payload.action,"CLEARED")
            t["risk_tier"] = tier_map.get(payload.action, "LOW_RISK")
            if payload.action == "FLAG_HIGH_RISK":
                _ledger.sender_status = "Frozen"
                if not any(b["tx_id"] == payload.tx_id for b in _ledger.blacklist):
                    _ledger.blacklist.append({"tx_id": payload.tx_id, "account": t["destination"], "risk_score": t["risk_score"], "timestamp": datetime.now().strftime("%H:%M:%S"), "reason": "Manual override by SOC Analyst"})
            return {"status": "updated", "tx": t}
    raise HTTPException(404, "Transaction not found")

@router.get("/blacklist")
def get_blacklist():
    return _ledger.blacklist
