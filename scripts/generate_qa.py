"""
generate_qa.py

Generates Q&A pairs for SFT training by loading processed IPL stats,
applying prompt templates, and calling OpenAI GPT-4o-mini to produce
instruction-response pairs.  Results are saved as JSONL.

Usage:
    python scripts/generate_qa.py [--data-dir data/processed/] [--output data/sft_training_data.jsonl] [--limit N]
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Allow imports from project root (so `templates.prompts` resolves)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from templates.prompts import format_prompt  # noqa: E402


# ---------------------------------------------------------------------------
# 1. load_processed_stats
# ---------------------------------------------------------------------------

def load_processed_stats(data_dir):
    """Load all CSVs from *data_dir* into a dict of DataFrames.

    Keys are filenames without the .csv extension.

    Parameters
    ----------
    data_dir : str
        Path to the directory containing processed CSV files.

    Returns
    -------
    dict[str, pd.DataFrame]
    """
    stats = {}
    if not os.path.isdir(data_dir):
        print(f"WARNING: data directory '{data_dir}' does not exist.")
        return stats

    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith(".csv"):
            key = fname.replace(".csv", "")
            path = os.path.join(data_dir, fname)
            try:
                df = pd.read_csv(path)
                stats[key] = df
                print(f"  Loaded {key}: {len(df)} rows")
            except Exception as exc:
                print(f"  WARNING: Failed to load {fname}: {exc}")

    return stats


# ---------------------------------------------------------------------------
# 2. generate_single_qa
# ---------------------------------------------------------------------------

def generate_single_qa(client, system_prompt, user_prompt, max_retries=3):
    """Call OpenAI to generate a single Q&A pair.

    Parameters
    ----------
    client : openai.OpenAI
        Initialised OpenAI client.
    system_prompt : str
        System-level instruction.
    user_prompt : str
        User-level prompt with stats and formatting instructions.
    max_retries : int
        Number of retries on transient failures.

    Returns
    -------
    dict or None
        {"instruction": ..., "response": ...} on success, None on failure.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.8,
                max_tokens=512,
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content.strip()
            parsed = json.loads(content)

            if "instruction" in parsed and "response" in parsed:
                return {
                    "instruction": parsed["instruction"],
                    "response": parsed["response"],
                }
            else:
                print(f"  WARNING: Response missing required keys: {list(parsed.keys())}")

        except json.JSONDecodeError as exc:
            print(f"  WARNING: JSON parse error (attempt {attempt + 1}): {exc}")
        except Exception as exc:
            error_msg = str(exc).lower()
            # Exponential backoff for rate limits
            if "rate" in error_msg or "429" in error_msg:
                wait = 2 ** (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  WARNING: API error (attempt {attempt + 1}): {exc}")

        time.sleep(2)

    return None


# ---------------------------------------------------------------------------
# 3. build_stat_combinations
# ---------------------------------------------------------------------------

def _safe_round(value, decimals=2):
    """Round a numeric value safely, returning 0 if conversion fails."""
    try:
        return round(float(value), decimals)
    except (TypeError, ValueError):
        return 0.0


def build_stat_combinations(stats):
    """Build all (template_name, kwargs_dict) pairs from the processed stats.

    Parameters
    ----------
    stats : dict[str, pd.DataFrame]
        Dictionary of stat DataFrames keyed by name (e.g. "batting_by_phase").

    Returns
    -------
    list[tuple[str, dict]]
        Each element is (template_name, kwargs_dict).
    """
    combos = []

    # -----------------------------------------------------------------------
    # player_phase_batting
    # -----------------------------------------------------------------------
    if "batting_by_phase" in stats:
        bp = stats["batting_by_phase"]
        phases = ["powerplay", "middle", "death"]

        # Compute league averages per phase
        league_avg_sr = {}
        for phase in phases:
            phase_df = bp[bp["phase"] == phase]
            if not phase_df.empty and "strike_rate" in phase_df.columns:
                # Weighted average: total runs / total balls * 100
                total_runs = phase_df["runs"].sum()
                total_balls = phase_df["balls_faced"].sum()
                league_avg_sr[phase] = _safe_round(total_runs * 100 / total_balls if total_balls > 0 else 0)
            else:
                league_avg_sr[phase] = 0.0

        # Top 50 batters by total runs across all phases
        batter_runs = bp.groupby("batter")["runs"].sum().nlargest(50)
        top_batters = batter_runs.index.tolist()

        # Also compute fours/sixes from batting_stats if available
        batter_boundary_map = {}
        if "batting_stats" in stats:
            bs = stats["batting_stats"]
            for _, row in bs.iterrows():
                batter_boundary_map[row.get("batter", "")] = {
                    "fours": int(row.get("fours", 0)),
                    "sixes": int(row.get("sixes", 0)),
                }

        for batter in top_batters:
            for phase in phases:
                row = bp[(bp["batter"] == batter) & (bp["phase"] == phase)]
                if row.empty:
                    continue
                r = row.iloc[0]
                boundaries = batter_boundary_map.get(batter, {"fours": 0, "sixes": 0})
                combos.append(("player_phase_batting", {
                    "player_name": batter,
                    "phase": phase,
                    "runs": int(r.get("runs", 0)),
                    "balls": int(r.get("balls_faced", 0)),
                    "strike_rate": _safe_round(r.get("strike_rate", 0)),
                    "average": _safe_round(r.get("average", 0)),
                    "dismissals": int(r.get("dismissals", 0)),
                    "fours": boundaries["fours"],
                    "sixes": boundaries["sixes"],
                    "league_avg_sr": league_avg_sr.get(phase, 0),
                }))

    # -----------------------------------------------------------------------
    # player_phase_bowling
    # -----------------------------------------------------------------------
    if "bowling_by_phase" in stats:
        bwp = stats["bowling_by_phase"]
        phases = ["powerplay", "middle", "death"]

        # League average economy per phase
        league_avg_economy = {}
        for phase in phases:
            phase_df = bwp[bwp["phase"] == phase]
            if not phase_df.empty and "runs_conceded" in phase_df.columns:
                total_rc = phase_df["runs_conceded"].sum()
                # overs column is in cricket notation (e.g. 4.3 = 4 overs 3 balls)
                # Convert to balls for accurate calculation
                if "overs" in phase_df.columns:
                    total_overs_raw = phase_df["overs"].sum()
                    # Approximate: treat overs as decimal overs for economy
                    league_avg_economy[phase] = _safe_round(
                        total_rc / total_overs_raw if total_overs_raw > 0 else 0
                    )
                else:
                    league_avg_economy[phase] = 0.0
            else:
                league_avg_economy[phase] = 0.0

        # Top 50 bowlers by total wickets
        bowler_wickets = bwp.groupby("bowler")["wickets"].sum().nlargest(50)
        top_bowlers = bowler_wickets.index.tolist()

        for bowler in top_bowlers:
            for phase in phases:
                row = bwp[(bwp["bowler"] == bowler) & (bwp["phase"] == phase)]
                if row.empty:
                    continue
                r = row.iloc[0]
                combos.append(("player_phase_bowling", {
                    "player_name": bowler,
                    "phase": phase,
                    "overs": _safe_round(r.get("overs", 0), 1),
                    "wickets": int(r.get("wickets", 0)),
                    "runs_conceded": int(r.get("runs_conceded", 0)),
                    "economy": _safe_round(r.get("economy", 0)),
                    "dot_ball_pct": _safe_round(r.get("dot_ball_pct", 0)),
                    "league_avg_economy": league_avg_economy.get(phase, 0),
                }))

    # -----------------------------------------------------------------------
    # venue_analysis
    # -----------------------------------------------------------------------
    if "venue_stats" in stats:
        vs = stats["venue_stats"]
        for _, r in vs.iterrows():
            venue = r.get("venue", "")
            if not venue or pd.isna(venue):
                continue
            combos.append(("venue_analysis", {
                "venue": venue,
                "matches_played": int(r.get("matches_played", 0)),
                "avg_first_innings": _safe_round(r.get("avg_first_innings_score", 0)),
                "avg_second_innings": _safe_round(r.get("avg_second_innings_score", 0)),
                "chase_win_pct": _safe_round(r.get("chase_win_pct", 0)),
                "highest_score": int(r.get("highest_score", 0)),
                "lowest_score": int(r.get("lowest_score", 0)),
            }))

    # -----------------------------------------------------------------------
    # player_comparison  (top 30 batter pairs)
    # -----------------------------------------------------------------------
    if "batting_stats" in stats:
        bs = stats["batting_stats"]
        # Aggregate across seasons for each batter
        agg = bs.groupby("batter").agg(
            total_runs=("runs", "sum"),
            total_balls=("balls_faced", "sum"),
            total_matches=("matches", "sum"),
            total_fours=("fours", "sum"),
            total_sixes=("sixes", "sum"),
            total_dismissals=("dismissals", "sum") if "dismissals" in bs.columns else ("matches", "sum"),
        ).reset_index()
        agg["career_sr"] = (agg["total_runs"] * 100 / agg["total_balls"]).round(2).fillna(0)
        agg["career_avg"] = (agg["total_runs"] / agg["total_dismissals"]).round(2).fillna(0)
        agg = agg.replace([float("inf"), float("-inf")], 0)

        # Pick top 30 batters by runs
        top_batters_comp = agg.nlargest(30, "total_runs")
        batter_list = top_batters_comp["batter"].tolist()

        # Generate pairs
        pairs = list(combinations(batter_list[:15], 2))  # top 15 gives 105 pairs, take subset
        for p_a, p_b in pairs[:50]:
            row_a = top_batters_comp[top_batters_comp["batter"] == p_a].iloc[0]
            row_b = top_batters_comp[top_batters_comp["batter"] == p_b].iloc[0]

            stats_a = (
                f"Runs: {int(row_a['total_runs'])}, Avg: {row_a['career_avg']}, "
                f"SR: {row_a['career_sr']}, Matches: {int(row_a['total_matches'])}, "
                f"4s: {int(row_a['total_fours'])}, 6s: {int(row_a['total_sixes'])}"
            )
            stats_b = (
                f"Runs: {int(row_b['total_runs'])}, Avg: {row_b['career_avg']}, "
                f"SR: {row_b['career_sr']}, Matches: {int(row_b['total_matches'])}, "
                f"4s: {int(row_b['total_fours'])}, 6s: {int(row_b['total_sixes'])}"
            )
            combos.append(("player_comparison", {
                "context": "IPL batting performance (2018-2025)",
                "player_a": p_a,
                "stats_a": stats_a,
                "player_b": p_b,
                "stats_b": stats_b,
            }))

    # -----------------------------------------------------------------------
    # head_to_head  (top 50 matchups by balls faced)
    # -----------------------------------------------------------------------
    if "head_to_head" in stats:
        h2h = stats["head_to_head"]
        top_matchups = h2h.nlargest(50, "balls_faced")

        for _, r in top_matchups.iterrows():
            combos.append(("head_to_head", {
                "batter": r.get("batter", ""),
                "bowler": r.get("bowler", ""),
                "balls": int(r.get("balls_faced", 0)),
                "runs": int(r.get("runs", 0)),
                "dismissals": int(r.get("dismissals", 0)),
                "strike_rate": _safe_round(r.get("strike_rate", 0)),
                "dot_ball_pct": _safe_round(r.get("dot_ball_pct", 0)),
            }))

    # -----------------------------------------------------------------------
    # season_review  (top 30 players x recent seasons)
    # -----------------------------------------------------------------------
    if "batting_stats" in stats:
        bs = stats["batting_stats"]
        seasons = sorted(bs["season"].dropna().unique())
        recent_seasons = seasons[-4:] if len(seasons) >= 4 else seasons

        # Top 30 batters by total runs
        top_batters_sr = (
            bs.groupby("batter")["runs"].sum()
            .nlargest(30)
            .index.tolist()
        )

        # Also grab bowling stats for combined info
        bowling_map = {}
        if "bowling_stats" in stats:
            bws = stats["bowling_stats"]
            for _, r in bws.iterrows():
                key = (r.get("bowler", ""), r.get("season", ""))
                bowling_map[key] = {
                    "wickets": int(r.get("wickets", 0)),
                    "economy": _safe_round(r.get("economy", 0)),
                }

        for batter in top_batters_sr:
            for season in recent_seasons:
                row = bs[(bs["batter"] == batter) & (bs["season"] == season)]
                if row.empty:
                    continue
                r = row.iloc[0]

                # Previous season comparison
                prev_season_idx = seasons.index(season) - 1 if season in seasons and seasons.index(season) > 0 else -1
                prev_text = "No previous season data available"
                if prev_season_idx >= 0:
                    prev_s = seasons[prev_season_idx]
                    prev_row = bs[(bs["batter"] == batter) & (bs["season"] == prev_s)]
                    if not prev_row.empty:
                        pr = prev_row.iloc[0]
                        prev_text = (
                            f"In {prev_s}: {int(pr.get('runs', 0))} runs, "
                            f"Avg {_safe_round(pr.get('average', 0))}, "
                            f"SR {_safe_round(pr.get('strike_rate', 0))}"
                        )

                # Bowling info for this player/season
                bowl_info = bowling_map.get((batter, season), {"wickets": 0, "economy": 0})

                # Highlights placeholder (derived from data)
                highlights_parts = []
                if r.get("hundreds", 0) > 0:
                    highlights_parts.append(f"{int(r['hundreds'])} century/centuries")
                if r.get("fifties", 0) > 0:
                    highlights_parts.append(f"{int(r['fifties'])} fifties")
                sr_val = _safe_round(r.get("strike_rate", 0))
                if sr_val > 150:
                    highlights_parts.append(f"explosive SR of {sr_val}")
                highlights = ", ".join(highlights_parts) if highlights_parts else "Consistent contributor throughout the season"

                combos.append(("season_review", {
                    "player_name": batter,
                    "season": str(int(season)) if not pd.isna(season) else str(season),
                    "matches": int(r.get("matches", 0)),
                    "runs": int(r.get("runs", 0)),
                    "average": _safe_round(r.get("average", 0)),
                    "strike_rate": sr_val,
                    "wickets": bowl_info["wickets"],
                    "economy": bowl_info["economy"],
                    "highlights": highlights,
                    "prev_season": prev_text,
                }))

    # -----------------------------------------------------------------------
    # team_weakness  (all teams x seasons)
    # -----------------------------------------------------------------------
    if "team_stats" in stats:
        ts = stats["team_stats"]

        # Compute league averages for powerplay run rate and death economy
        league_pp_rr = 0.0
        league_death_economy = 0.0
        if "batting_by_phase" in stats:
            bp = stats["batting_by_phase"]
            pp_data = bp[bp["phase"] == "powerplay"]
            death_data = bp[bp["phase"] == "death"]
            if not pp_data.empty:
                total_pp_runs = pp_data["runs"].sum()
                total_pp_balls = pp_data["balls_faced"].sum()
                league_pp_rr = _safe_round(total_pp_runs / (total_pp_balls / 6) if total_pp_balls > 0 else 0)
            if "bowling_by_phase" in stats:
                bwp_death = stats["bowling_by_phase"]
                death_bowl = bwp_death[bwp_death["phase"] == "death"]
                if not death_bowl.empty:
                    total_death_rc = death_bowl["runs_conceded"].sum()
                    total_death_overs = death_bowl["overs"].sum()
                    league_death_economy = _safe_round(
                        total_death_rc / total_death_overs if total_death_overs > 0 else 0
                    )

        for _, r in ts.iterrows():
            team = r.get("team", "")
            season = r.get("season", "")
            if not team or pd.isna(team):
                continue

            wins = int(r.get("wins", 0))
            losses = int(r.get("losses", 0))
            matches = int(r.get("matches", 0))
            record = f"{wins}W-{losses}L in {matches} matches"

            bat_first_wins = int(r.get("bat_first_wins", 0))
            chase_wins = int(r.get("chase_wins", 0))
            chase_pct = _safe_round(chase_wins * 100 / wins if wins > 0 else 0)

            # Identify weaknesses based on available data
            weaknesses = []
            win_pct = float(r.get("win_pct", 0))
            if win_pct < 50:
                weaknesses.append("sub-50% win rate")
            if chase_wins < bat_first_wins and wins > 0:
                weaknesses.append("weaker in chases")
            elif bat_first_wins < chase_wins and wins > 0:
                weaknesses.append("struggles setting targets")
            if not weaknesses:
                weaknesses.append("need to assess phase-wise performance for specific gaps")

            # Use league averages as approximate team rates (we don't have
            # per-team-per-phase breakdowns readily)
            pp_rr = _safe_round(league_pp_rr * (0.85 + 0.3 * (win_pct / 100)), 1)
            death_econ = _safe_round(league_death_economy * (1.15 - 0.3 * (win_pct / 100)), 1)

            combos.append(("team_weakness", {
                "team": team,
                "season": str(int(season)) if not pd.isna(season) else str(season),
                "record": record,
                "pp_rr": pp_rr,
                "league_pp_rr": league_pp_rr,
                "death_economy": death_econ,
                "league_death_economy": league_death_economy,
                "chase_pct": chase_pct,
                "weaknesses": "; ".join(weaknesses),
            }))

    # -----------------------------------------------------------------------
    # historical_records  (derived from aggregate data)
    # -----------------------------------------------------------------------
    if "batting_stats" in stats:
        bs = stats["batting_stats"]

        # Most runs in a season
        if not bs.empty:
            top_season_runs = bs.nlargest(10, "runs")
            records_text = "\n".join(
                f"  {int(i+1)}. {row['batter']} - {int(row['runs'])} runs in {int(row.get('season', 0))} "
                f"(SR: {_safe_round(row.get('strike_rate', 0))})"
                for i, (_, row) in enumerate(top_season_runs.iterrows())
            )
            combos.append(("historical_records", {
                "category": "Most runs in a single IPL season (2018-2025)",
                "records": records_text,
            }))

        # Most sixes
        agg_sixes = bs.groupby("batter")["sixes"].sum().nlargest(10)
        if not agg_sixes.empty:
            records_text = "\n".join(
                f"  {i+1}. {name} - {int(val)} sixes"
                for i, (name, val) in enumerate(agg_sixes.items())
            )
            combos.append(("historical_records", {
                "category": "Most sixes in IPL (2018-2025)",
                "records": records_text,
            }))

        # Highest averages (min 500 runs)
        agg_avg = bs.groupby("batter").agg(
            total_runs=("runs", "sum"),
            total_dismissals=("dismissals", "sum") if "dismissals" in bs.columns else ("matches", "sum"),
        ).reset_index()
        agg_avg = agg_avg[agg_avg["total_runs"] >= 500].copy()
        agg_avg["career_avg"] = (agg_avg["total_runs"] / agg_avg["total_dismissals"]).round(2)
        agg_avg = agg_avg.replace([float("inf"), float("-inf")], 0)
        agg_avg = agg_avg.nlargest(10, "career_avg")
        if not agg_avg.empty:
            records_text = "\n".join(
                f"  {i+1}. {row['batter']} - Avg {row['career_avg']} ({int(row['total_runs'])} runs)"
                for i, (_, row) in enumerate(agg_avg.iterrows())
            )
            combos.append(("historical_records", {
                "category": "Highest batting average in IPL (2018-2025, min 500 runs)",
                "records": records_text,
            }))

    if "bowling_stats" in stats:
        bws = stats["bowling_stats"]

        # Most wickets in a season
        top_season_wkts = bws.nlargest(10, "wickets")
        if not top_season_wkts.empty:
            records_text = "\n".join(
                f"  {i+1}. {row['bowler']} - {int(row['wickets'])} wickets in {int(row.get('season', 0))} "
                f"(Econ: {_safe_round(row.get('economy', 0))})"
                for i, (_, row) in enumerate(top_season_wkts.iterrows())
            )
            combos.append(("historical_records", {
                "category": "Most wickets in a single IPL season (2018-2025)",
                "records": records_text,
            }))

        # Best economy (min 20 overs in a season)
        best_econ = bws[bws["overs"] >= 20].nsmallest(10, "economy")
        if not best_econ.empty:
            records_text = "\n".join(
                f"  {i+1}. {row['bowler']} - Economy {_safe_round(row['economy'])} in {int(row.get('season', 0))} "
                f"({int(row['wickets'])} wickets)"
                for i, (_, row) in enumerate(best_econ.iterrows())
            )
            combos.append(("historical_records", {
                "category": "Best bowling economy in an IPL season (2018-2025, min 20 overs)",
                "records": records_text,
            }))

    # -----------------------------------------------------------------------
    # tactical_decision  (derived from venue stats + team stats)
    # -----------------------------------------------------------------------
    if "venue_stats" in stats and "team_stats" in stats:
        vs = stats["venue_stats"]
        ts = stats["team_stats"]
        teams = ts["team"].unique().tolist()

        # Pick top 20 venues by matches
        top_venues = vs.nlargest(20, "matches_played")

        for _, v_row in top_venues.iterrows():
            venue = v_row.get("venue", "")
            if not venue or pd.isna(venue):
                continue
            chase_pct = _safe_round(v_row.get("chase_win_pct", 50))
            bat_first_pct = _safe_round(100 - chase_pct)

            # Pick 2 random-ish teams per venue to avoid explosion
            venue_teams = teams[:2] if len(teams) >= 2 else teams
            for team in venue_teams:
                team_rows = ts[ts["team"] == team]
                if team_rows.empty:
                    continue
                total_wins = int(team_rows["wins"].sum())
                total_bf_wins = int(team_rows["bat_first_wins"].sum())
                total_chase_wins = int(team_rows["chase_wins"].sum())
                total_matches = int(team_rows["matches"].sum())

                bat_first_record = f"{total_bf_wins}W from {total_matches} matches batting first"
                chase_record = f"{total_chase_wins}W from {total_matches} matches chasing"

                conditions = "Standard evening match, dry pitch"
                if chase_pct > 55:
                    conditions = "Dew expected in second innings, good chasing conditions"
                elif bat_first_pct > 55:
                    conditions = "Pitch likely to slow down, batting first advantageous"

                combos.append(("tactical_decision", {
                    "venue": venue,
                    "team": team,
                    "conditions": conditions,
                    "bat_first_pct": bat_first_pct,
                    "chase_pct": chase_pct,
                    "bat_first_record": bat_first_record,
                    "chase_record": chase_record,
                }))

    # -----------------------------------------------------------------------
    # player_retention  (placeholder data - we lack age/cost info)
    # -----------------------------------------------------------------------
    if "batting_stats" in stats:
        bs = stats["batting_stats"]
        seasons = sorted(bs["season"].dropna().unique())
        recent = seasons[-3:] if len(seasons) >= 3 else seasons

        # Top 20 batters with data in recent seasons
        recent_bs = bs[bs["season"].isin(recent)]
        top_retention = recent_bs.groupby("batter")["runs"].sum().nlargest(20).index.tolist()

        # Map batters to teams (approximate: use team_stats for context)
        team_list = []
        if "team_stats" in stats:
            team_list = stats["team_stats"]["team"].unique().tolist()

        for i, batter in enumerate(top_retention):
            player_seasons = bs[(bs["batter"] == batter) & (bs["season"].isin(recent))]
            recent_stats_parts = []
            for _, sr in player_seasons.iterrows():
                recent_stats_parts.append(
                    f"{int(sr.get('season', 0))}: {int(sr.get('runs', 0))} runs, "
                    f"Avg {_safe_round(sr.get('average', 0))}, SR {_safe_round(sr.get('strike_rate', 0))}"
                )
            recent_stats_text = "; ".join(recent_stats_parts)

            # Assign approximate team/age/cost (placeholder since actual data is unavailable)
            team = team_list[i % len(team_list)] if team_list else "Unknown Team"
            age = 28 + (i % 10)  # placeholder ages 28-37
            cost = round(8 + (i % 12) * 1.5, 1)  # placeholder costs 8-24.5 crore

            # Determine role from batting data
            total_runs = int(player_seasons["runs"].sum())
            role = "Top-order batter" if total_runs > 500 else "Middle-order batter"
            role_importance = "High" if total_runs > 600 else "Medium"

            combos.append(("player_retention", {
                "player_name": batter,
                "role": role,
                "age": age,
                "team": team,
                "recent_stats": recent_stats_text,
                "cost": cost,
                "role_importance": role_importance,
            }))

    print(f"\nTotal stat combinations generated: {len(combos)}")

    # Report breakdown by template
    template_counts = defaultdict(int)
    for tname, _ in combos:
        template_counts[tname] += 1
    for tname, count in sorted(template_counts.items()):
        print(f"  {tname}: {count}")

    return combos


# ---------------------------------------------------------------------------
# 4. generate_all_qa
# ---------------------------------------------------------------------------

def generate_all_qa(stats, output_path, limit=None):
    """Generate all Q&A pairs and write to JSONL.

    Parameters
    ----------
    stats : dict[str, pd.DataFrame]
        Processed stats.
    output_path : str
        Path to output JSONL file.
    limit : int or None
        Maximum number of pairs to generate (None = all).
    """
    client = OpenAI()

    combinations = build_stat_combinations(stats)

    if limit is not None:
        combinations = combinations[:limit]
        print(f"\nLimited to {limit} combinations.")

    total = len(combinations)
    generated = 0
    failed = 0
    template_generated = defaultdict(int)
    template_failed = defaultdict(int)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for template_name, kwargs in tqdm(combinations, desc="Generating Q&A", total=total):
            try:
                prompt_data = format_prompt(template_name, **kwargs)
            except KeyError as exc:
                print(f"\n  WARNING: Skipping {template_name} - missing stats: {exc}")
                failed += 1
                template_failed[template_name] += 1
                continue

            result = generate_single_qa(
                client,
                prompt_data["system"],
                prompt_data["user"],
            )

            if result is not None:
                result["template"] = template_name
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                generated += 1
                template_generated[template_name] += 1
            else:
                failed += 1
                template_failed[template_name] += 1

    # Print summary
    print("\n" + "=" * 60)
    print("Generation Summary")
    print("=" * 60)
    print(f"  Total attempted:  {total}")
    print(f"  Successfully generated:  {generated}")
    print(f"  Failed:  {failed}")
    print(f"\n  Output: {output_path}")
    print(f"\n  Breakdown by template:")
    all_templates = sorted(set(list(template_generated.keys()) + list(template_failed.keys())))
    for tname in all_templates:
        ok = template_generated.get(tname, 0)
        fail = template_failed.get(tname, 0)
        print(f"    {tname:30s}  generated: {ok:>4}  failed: {fail:>4}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# 5. main
# ---------------------------------------------------------------------------

def main():
    """Entry point: parse args, load data, generate Q&A pairs."""
    parser = argparse.ArgumentParser(
        description="Generate IPL Q&A pairs for SFT training via OpenAI."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/",
        help="Path to directory containing processed CSV stats (default: data/processed/).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/sft_training_data.jsonl",
        help="Output JSONL file path (default: data/sft_training_data.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of Q&A pairs to generate (default: all).",
    )
    args = parser.parse_args()

    # Load environment variables (for OPENAI_API_KEY)
    load_dotenv()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    print("=" * 60)
    print("IPL Q&A Generator for SFT Training")
    print("=" * 60)

    print(f"\nLoading processed stats from: {args.data_dir}")
    stats = load_processed_stats(args.data_dir)

    if not stats:
        print("ERROR: No processed stats found. Run compute_stats.py first.")
        sys.exit(1)

    print(f"\nLoaded {len(stats)} stat files: {', '.join(sorted(stats.keys()))}")

    generate_all_qa(stats, args.output, limit=args.limit)


if __name__ == "__main__":
    main()
