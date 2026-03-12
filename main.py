"""
main.py

CLI with --steps, --vol, --mm, --rt, --mo, --arb flags

# main.py is the entry point and command-line interface (CLI) that collects parameters,
#  prepares the configuration, and launches the simulation.

-------
Entry point for the LOB Quant Core Engine.

Usage:
    python main.py                          # default config
    python main.py --steps 1000 --vol 0.03  # custom params
    python main.py --help

-------

                                        CLI (main.py)
                                             │
                                             │ parse parameters
                                             ▼
                                        Config objects
                                        (SimConfig, AgentMix)
                                             │
                                             ▼
                                        Simulator
                                        (simulations.runner)
                                             │
                                             ▼
                                        Market simulation
                                             │
                                             ▼
                                        CSV dataset output


"""




import argparse
from simulations.order_flow import SimConfig, AgentMix
from simulations.runner import Simulator

# parser ==> reads input data and converts it into a structured format data the program can understand and use.

def parse_args():
    p = argparse.ArgumentParser(description="LOB Quant Core Engine")    # This creates a command-line parser that understands arguments like: seed, vol, steps, etc.
    p.add_argument("--steps",       type=int,   default=500,   help="Simulation ticks")
    p.add_argument("--price",       type=float, default=100.0, help="Starting mid-price")
    p.add_argument("--vol",         type=float, default=0.002, help="Volatility per tick (σ)")
    p.add_argument("--arrival",     type=float, default=5.0,   help="Mean orders/tick (Poisson λ)")
    p.add_argument("--max-qty",     type=float, default=50.0,  help="Max order size")
    p.add_argument("--spread",      type=float, default=0.05,  help="Market maker target spread")
    p.add_argument("--seed",        type=int,   default=42,    help="Random seed")
    p.add_argument("--output",      type=str,   default=None)

    # Agent mix
    p.add_argument("--mm",   type=float, default=0.35, help="Market maker fraction")
    p.add_argument("--rt",   type=float, default=0.35, help="Retail trader fraction")
    p.add_argument("--mo",   type=float, default=0.20, help="Momentum trader fraction")
    p.add_argument("--arb",  type=float, default=0.10, help="Arbitrageur fraction")

    return p.parse_args()


def main():
    args = parse_args()

    # Validate agent mix sums to 1
    total = args.mm + args.rt + args.mo + args.arb
    if abs(total - 1.0) > 1e-4:                         # tollarence of error upto 0.0001

        print(f"[ERROR] Agent mix must sum to 1.0 (got {total:.4f}). Normalising...")
        # If the fractions don’t sum to 1, the code normalizes them so their total becomes 1.
        args.mm  /= total
        args.rt  /= total
        args.mo  /= total
        args.arb /= total

# This code is creating configuration objects for the simulation using the values parsed from the command line (args)
# store settings or parameters used to run a program or system. 
# Instead of passing many separate variables around, we group related settings into a single object. 

    mix = AgentMix(
        market_maker    = args.mm,
        retail_trader   = args.rt,
        momentum_trader = args.mo,
        arbitrageur     = args.arb,
    )

# This obj that is made can be used later , instead of constantly using the params every time
# instead of    run_simulation(seed, steps, price, vol, arrival, max_qty, spread, mix)
# cfg = run_simulation(seed, steps, price, vol, arrival, max_qty, spread, mix)
# cfg.arrivale_rate, etc.

    cfg = SimConfig(
        seed            = args.seed,
        n_steps         = args.steps,
        base_price      = args.price,
        volatility      = args.vol,
        arrival_rate    = args.arrival,
        max_order_size  = args.max_qty,
        spread_target   = args.spread,
        agent_mix       = mix,
    )

    print("=" * 60)
    print("  LOB Quant Core Engine")
    print("=" * 60)
    print(f"  Steps        : {cfg.n_steps}")
    print(f"  Base price   : {cfg.base_price}")
    print(f"  Volatility   : {cfg.volatility}")
    print(f"  Arrival rate : {cfg.arrival_rate} orders/tick")
    print(f"  Agent mix    : MM={mix.market_maker:.0%}  RT={mix.retail_trader:.0%}"
          f"  MO={mix.momentum_trader:.0%}  ARB={mix.arbitrageur:.0%}")
    print("=" * 60)

    output_file = args.output if args.output else f"lob_simulation_{args.seed}.csv"
    # You can still override with --output custom_name.csv if needed.


    # Starting the Simulation
    sim = Simulator(cfg, output_dir="data")
    out = sim.run(output_filename=output_file)

    print("\n✅ Simulation complete.")
    print(f"   Dataset saved to: {out}")
    print(f"   Rows: {cfg.n_steps}  |  Columns: 13")
    print("\nColumns in output:")
    print("  timestamp, mid_price, best_bid, best_ask, spread, spread_bps,")
    print("  total_bid_vol, total_ask_vol, depth_imbalance, ofi,")
    print("  realized_vol, kyle_lambda, last_slippage_bps")
    print("\nNext step: plug this CSV into your ML model (Stage 4).")


if __name__ == "__main__":
    main()



