"""TransactionCostModel — Realistic transaction cost modeling for backtesting.

Addresses a critical source of backtest-to-live divergence: the OptionsPro
backtester assumed ZERO transaction costs, inflating returns by omitting
commissions, exchange fees, regulatory fees, and slippage.

For a typical 2-leg credit spread (1 contract), round-trip costs are ~$3.52:
    Commission:  $0.65 × 2 legs × 2 sides × 1 contract = $2.60
    Exchange:    $0.15 × 2 × 2 × 1 = $0.60
    Regulatory:  $0.03 × 2 × 2 × 1 = $0.12
    Slippage:    $0.05 × 2 × 2 × 1 = $0.20
    Total:       $3.52

For a 4-leg iron condor (1 contract), round-trip costs are ~$7.04:
    Same per-unit rates × 4 legs × 2 sides × 1 contract = $7.04

At 200 trades/year with avg 3-leg spread, that's ~$1,056/year in friction
that was invisible in the old backtest.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger("optionsultra.transaction_costs")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TransactionCosts:
    """Configuration for transaction cost modeling.

    Attributes:
        commission_per_contract: Broker commission per contract per leg per side.
            Industry standard for active traders: $0.50–$0.65.
            Default: $0.65 (TradeStation standard).

        exchange_fee_per_contract: Exchange fee per contract.
            Varies by exchange; $0.10–$0.20 typical.
            Default: $0.15.

        regulatory_fee_per_contract: SEC/FINRA/OCC regulatory fees per contract.
            Typically $0.02–$0.05 combined.
            Default: $0.03.

        slippage_model: How slippage is computed.
            "proportional" — slippage is a fraction of the option price.
            "fixed" — flat dollar amount per leg.
            Default: "proportional".

        slippage_per_leg: Dollar slippage per contract per leg.
            Represents the cost of NOT getting filled at midpoint.
            Default: $0.05 per contract per leg.

    Example:
        >>> costs = TransactionCosts(commission_per_contract=0.50)
        >>> costs.commission_per_contract
        0.50
    """

    commission_per_contract: float = 0.65
    exchange_fee_per_contract: float = 0.15
    regulatory_fee_per_contract: float = 0.03
    slippage_model: str = "proportional"
    slippage_per_leg: float = 0.05


# ---------------------------------------------------------------------------
# TransactionCostModel
# ---------------------------------------------------------------------------

class TransactionCostModel:
    """Compute realistic transaction costs for options trades.

    Encapsulates all fee components (commission, exchange, regulatory,
    slippage) and provides methods for round-trip and entry-only cost
    estimation.

    Parameters:
        config: TransactionCosts dataclass with fee schedule.

    Example:
        >>> model = TransactionCostModel(TransactionCosts())
        >>> model.compute_round_trip_cost(num_legs=2, num_contracts=1)
        3.52
        >>> model.compute_round_trip_cost(num_legs=4, num_contracts=1)
        7.04
    """

    def __init__(self, config: Optional[TransactionCosts] = None) -> None:
        self.config = config or TransactionCosts()
        self._per_contract_cost = (
            self.config.commission_per_contract
            + self.config.exchange_fee_per_contract
            + self.config.regulatory_fee_per_contract
            + self.config.slippage_per_leg
        )
        logger.debug(
            "TransactionCostModel initialized: per_contract_cost=$%.4f  "
            "commission=$%.2f  exchange=$%.2f  reg=$%.2f  slippage=$%.2f",
            self._per_contract_cost,
            self.config.commission_per_contract,
            self.config.exchange_fee_per_contract,
            self.config.regulatory_fee_per_contract,
            self.config.slippage_per_leg,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_round_trip_cost(
        self, num_legs: int, num_contracts: int
    ) -> float:
        """Compute total cost for entry + exit of an options spread.

        Formula:
            total = per_contract_cost × num_legs × 2 (sides) × num_contracts

        Where per_contract_cost = commission + exchange + regulatory + slippage.

        Worked Examples:
            2-leg spread, 1 contract:
                per_contract_cost = 0.65 + 0.15 + 0.03 + 0.05 = $0.88
                total = 0.88 × 2 legs × 2 sides × 1 contract = $3.52

            4-leg iron condor, 1 contract:
                total = 0.88 × 4 legs × 2 sides × 1 contract = $7.04

            2-leg spread, 5 contracts:
                total = 0.88 × 2 × 2 × 5 = $17.60

        Parameters:
            num_legs: Number of option legs (1=single, 2=vertical, 4=IC/butterfly).
            num_contracts: Number of contracts per leg.

        Returns:
            Total round-trip cost in dollars.

        Raises:
            ValueError: If num_legs < 1 or num_contracts < 1.
        """
        if num_legs < 1:
            raise ValueError(f"num_legs must be >= 1, got {num_legs}")
        if num_contracts < 1:
            raise ValueError(f"num_contracts must be >= 1, got {num_contracts}")

        total = self._per_contract_cost * num_legs * 2 * num_contracts
        return round(total, 4)

    def compute_entry_cost(
        self, num_legs: int, num_contracts: int
    ) -> float:
        """Compute entry-only cost (half of round trip).

        Formula:
            entry_cost = round_trip_cost / 2

        Worked Example:
            2-leg spread, 1 contract:
                round_trip = $3.52
                entry_cost = $3.52 / 2 = $1.76

        Parameters:
            num_legs: Number of option legs.
            num_contracts: Number of contracts per leg.

        Returns:
            Entry-only cost in dollars.
        """
        return self.compute_round_trip_cost(num_legs, num_contracts) / 2.0

    def compute_exit_cost(
        self, num_legs: int, num_contracts: int
    ) -> float:
        """Compute exit-only cost (half of round trip).

        Identical to entry_cost by symmetry, but provided for API clarity.

        Parameters:
            num_legs: Number of option legs.
            num_contracts: Number of contracts per leg.

        Returns:
            Exit-only cost in dollars.
        """
        return self.compute_round_trip_cost(num_legs, num_contracts) / 2.0

    def compute_cost_as_pct_of_premium(
        self,
        num_legs: int,
        num_contracts: int,
        premium_per_contract: float,
    ) -> float:
        """Express round-trip cost as a percentage of premium collected/paid.

        This is critical for evaluating trade viability — if transaction costs
        exceed 10% of premium, the trade is likely not worth taking.

        Formula:
            cost_pct = round_trip_cost / (premium_per_contract × num_contracts × 100)

        The ×100 converts per-share premium to per-contract (100 shares/contract).

        Worked Example:
            2-leg credit spread, 1 contract, $0.50 credit:
                round_trip = $3.52
                total_premium = $0.50 × 1 × 100 = $50.00
                cost_pct = $3.52 / $50.00 = 7.04%

            2-leg credit spread, 1 contract, $0.20 credit:
                cost_pct = $3.52 / ($0.20 × 100) = 17.6% ← trade may not be viable

        Parameters:
            num_legs: Number of option legs.
            num_contracts: Number of contracts per leg.
            premium_per_contract: Per-share premium (not per-contract).

        Returns:
            Transaction cost as fraction of total premium (0.07 = 7%).
        """
        if premium_per_contract <= 0 or num_contracts < 1:
            return float("inf")

        round_trip = self.compute_round_trip_cost(num_legs, num_contracts)
        total_premium = abs(premium_per_contract) * num_contracts * 100
        return round_trip / total_premium if total_premium > 0 else float("inf")

    def is_trade_viable(
        self,
        num_legs: int,
        num_contracts: int,
        premium_per_contract: float,
        max_cost_pct: float = 0.10,
    ) -> bool:
        """Check if transaction costs make this trade unviable.

        A trade is considered unviable if costs exceed max_cost_pct of premium.

        Parameters:
            num_legs: Number of option legs.
            num_contracts: Number of contracts per leg.
            premium_per_contract: Per-share premium.
            max_cost_pct: Maximum acceptable cost percentage (default 10%).

        Returns:
            True if trade is viable, False if costs are too high.
        """
        cost_pct = self.compute_cost_as_pct_of_premium(
            num_legs, num_contracts, premium_per_contract
        )
        viable = cost_pct <= max_cost_pct
        if not viable:
            logger.info(
                "Trade NOT viable: cost=%.2f%% > max=%.2f%% "
                "(legs=%d, contracts=%d, premium=$%.2f)",
                cost_pct * 100,
                max_cost_pct * 100,
                num_legs,
                num_contracts,
                premium_per_contract,
            )
        return viable

    @classmethod
    def from_config_dict(cls, config_dict: Dict[str, Any]) -> "TransactionCostModel":
        """Create from a config dictionary (e.g., YAML section).

        Expected keys match TransactionCosts field names:
            commission_per_contract, exchange_fee_per_contract,
            regulatory_fee_per_contract, slippage_model, slippage_per_leg.

        Parameters:
            config_dict: Dictionary with cost parameters.

        Returns:
            Configured TransactionCostModel instance.
        """
        costs = TransactionCosts(
            commission_per_contract=float(config_dict.get("commission_per_contract", 0.65)),
            exchange_fee_per_contract=float(config_dict.get("exchange_fee_per_contract", 0.15)),
            regulatory_fee_per_contract=float(config_dict.get("regulatory_fee_per_contract", 0.03)),
            slippage_model=str(config_dict.get("slippage_model", "proportional")),
            slippage_per_leg=float(config_dict.get("slippage_per_leg", 0.05)),
        )
        return cls(config=costs)

    def __repr__(self) -> str:
        return (
            f"TransactionCostModel(commission=${self.config.commission_per_contract:.2f}, "
            f"exchange=${self.config.exchange_fee_per_contract:.2f}, "
            f"reg=${self.config.regulatory_fee_per_contract:.2f}, "
            f"slippage=${self.config.slippage_per_leg:.2f})"
        )
