"""
compute_stats.py

Computes aggregated IPL cricket statistics from raw ball-by-ball and match
data (Kaggle patrickb1912 dataset, 2018-2025 seasons).

Reads:
    data/raw/matches_2018_2025.csv
    data/raw/deliveries_2018_2025.csv

Outputs processed CSVs to:
    data/processed/
"""

import os
import warnings
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _col(df, candidates):
    """Return the first column name from *candidates* that exists in *df*,
    or None if none match."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _safe_div(numerator, denominator, fill=0.0):
    """Element-wise safe division, replacing inf/NaN with *fill*."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    return result.replace([np.inf, -np.inf], np.nan).fillna(fill)


def _warn_missing(context, expected, actual):
    """Print a warning listing any expected columns missing from *actual*."""
    missing = set(expected) - set(actual)
    if missing:
        warnings.warn(f"[{context}] Missing columns: {sorted(missing)}")


# ---------------------------------------------------------------------------
# 1. load_data
# ---------------------------------------------------------------------------

def load_data(data_dir):
    """Load matches and deliveries CSVs from *data_dir*/raw/.

    Returns
    -------
    matches : pd.DataFrame
    deliveries : pd.DataFrame
    """
    raw_dir = os.path.join(data_dir, "raw")
    matches_path = os.path.join(raw_dir, "matches_2018_2025.csv")
    deliveries_path = os.path.join(raw_dir, "deliveries_2018_2025.csv")

    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)

    # Normalise season column — handle strings like '2020/21'
    if "season" in matches.columns:
        def _parse_season(s):
            s = str(s)
            for part in s.split('/'):
                if len(part) == 4 and part.isdigit():
                    return int(part)
            try:
                return int(float(s))
            except (ValueError, TypeError):
                return 0
        matches["season"] = matches["season"].apply(_parse_season)

    # Normalise common column-name variants so downstream code can rely on
    # a single canonical name.
    rename_map_del = {}
    if "batsman" in deliveries.columns and "batter" not in deliveries.columns:
        rename_map_del["batsman"] = "batter"
    if "runs_off_bat" in deliveries.columns and "batsman_runs" not in deliveries.columns:
        rename_map_del["runs_off_bat"] = "batsman_runs"
    if "extras" in deliveries.columns and "extra_runs" not in deliveries.columns:
        rename_map_del["extras"] = "extra_runs"
    if "wicket" in deliveries.columns and "is_wicket" not in deliveries.columns:
        rename_map_del["wicket"] = "is_wicket"
    if deliveries.columns.isin(["match_id"]).any() and "id" not in deliveries.columns:
        rename_map_del["match_id"] = "id"
    if rename_map_del:
        deliveries = deliveries.rename(columns=rename_map_del)

    rename_map_match = {}
    if "Season" in matches.columns and "season" not in matches.columns:
        rename_map_match["Season"] = "season"
    if "match_id" in matches.columns and "id" not in matches.columns:
        rename_map_match["match_id"] = "id"
    if rename_map_match:
        matches = matches.rename(columns=rename_map_match)

    # If deliveries lack a season column, merge from matches
    if "season" not in deliveries.columns and "id" in deliveries.columns and "id" in matches.columns:
        if "season" in matches.columns:
            deliveries = deliveries.merge(
                matches[["id", "season"]].drop_duplicates(), on="id", how="left"
            )

    # If deliveries lack venue, merge from matches
    if "venue" not in deliveries.columns and "id" in deliveries.columns and "id" in matches.columns:
        if "venue" in matches.columns:
            deliveries = deliveries.merge(
                matches[["id", "venue"]].drop_duplicates(), on="id", how="left"
            )

    print(f"Loaded {len(matches)} matches and {len(deliveries)} deliveries.")
    return matches, deliveries


# ---------------------------------------------------------------------------
# 2. get_over_phase
# ---------------------------------------------------------------------------

def get_over_phase(over):
    """Return the phase name for a 0-indexed over number.

    Powerplay: overs 0-5
    Middle:    overs 6-15
    Death:     overs 16-19
    """
    if over <= 5:
        return "powerplay"
    elif over <= 15:
        return "middle"
    else:
        return "death"


# ---------------------------------------------------------------------------
# 3. compute_batting_stats
# ---------------------------------------------------------------------------

def compute_batting_stats(deliveries, matches):
    """Aggregated batting stats grouped by batter and season.

    Returns DataFrame with columns:
        batter, season, matches, innings, runs, balls_faced, average,
        strike_rate, fours, sixes, fifties, hundreds
    """
    try:
        batter_col = _col(deliveries, ["batter", "batsman"])
        runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissed_col = _col(deliveries, ["player_dismissed"])

        if batter_col is None or runs_col is None:
            warnings.warn("[compute_batting_stats] Required columns (batter/batsman_runs) not found.")
            return pd.DataFrame()

        df = deliveries.copy()

        # Identify legal deliveries (exclude wides and no-balls for balls faced)
        wide_col = _col(df, ["wides", "wide_runs"])
        noball_col = _col(df, ["noballs", "noball_runs"])
        df["_legal"] = True
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = False
        # No-balls: batter faces the ball, so count them as legal for balls_faced

        # Dismissals attributed to batter
        df["_dismissed"] = 0
        if dismissed_col and batter_col:
            df.loc[df[dismissed_col] == df[batter_col], "_dismissed"] = 1
        elif wicket_col:
            df["_dismissed"] = df[wicket_col].fillna(0).astype(int)

        # Per-innings runs for milestones
        innings_runs = (
            df.groupby(["id", "inning", batter_col])[runs_col]
            .sum()
            .reset_index()
            .rename(columns={runs_col: "innings_runs"})
        )
        if "season" in df.columns:
            season_map = df[["id", "season"]].drop_duplicates()
            innings_runs = innings_runs.merge(season_map, on="id", how="left")

        innings_runs["_fifty"] = ((innings_runs["innings_runs"] >= 50) & (innings_runs["innings_runs"] < 100)).astype(int)
        innings_runs["_hundred"] = (innings_runs["innings_runs"] >= 100).astype(int)

        milestones = (
            innings_runs.groupby([batter_col, "season"])
            .agg(fifties=("_fifty", "sum"), hundreds=("_hundred", "sum"), innings=("innings_runs", "size"))
            .reset_index()
        )

        # Main aggregation
        agg_dict = {
            runs_col: "sum",
            "_legal": "sum",
            "_dismissed": "sum",
        }
        if runs_col in df.columns:
            df["_four"] = (df[runs_col] == 4).astype(int)
            df["_six"] = (df[runs_col] == 6).astype(int)
            agg_dict["_four"] = "sum"
            agg_dict["_six"] = "sum"

        grouped = df.groupby([batter_col, "season"]).agg(agg_dict).reset_index()
        grouped = grouped.rename(columns={
            runs_col: "runs",
            "_legal": "balls_faced",
            "_dismissed": "dismissals",
            "_four": "fours",
            "_six": "sixes",
        })

        # Matches per batter per season
        match_counts = (
            df.groupby([batter_col, "season"])["id"]
            .nunique()
            .reset_index()
            .rename(columns={"id": "matches"})
        )

        result = grouped.merge(match_counts, on=[batter_col, "season"], how="left")
        result = result.merge(milestones, on=[batter_col, "season"], how="left")

        result["average"] = _safe_div(result["runs"], result["dismissals"])
        result["strike_rate"] = _safe_div(result["runs"] * 100, result["balls_faced"])

        result = result.rename(columns={batter_col: "batter"})
        cols = [
            "batter", "season", "matches", "innings", "runs", "balls_faced",
            "average", "strike_rate", "fours", "sixes", "fifties", "hundreds",
        ]
        for c in cols:
            if c not in result.columns:
                result[c] = 0
        result = result[cols].sort_values(["season", "runs"], ascending=[True, False]).reset_index(drop=True)
        return result

    except Exception as e:
        warnings.warn(f"[compute_batting_stats] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 4. compute_batting_by_phase
# ---------------------------------------------------------------------------

def compute_batting_by_phase(deliveries):
    """Batting stats split by phase (powerplay / middle / death).

    Returns DataFrame with columns:
        batter, phase, runs, balls_faced, strike_rate, dismissals, average
    """
    try:
        batter_col = _col(deliveries, ["batter", "batsman"])
        runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissed_col = _col(deliveries, ["player_dismissed"])

        if batter_col is None or runs_col is None or "over" not in deliveries.columns:
            warnings.warn("[compute_batting_by_phase] Required columns not found.")
            return pd.DataFrame()

        df = deliveries.copy()
        df["phase"] = df["over"].apply(get_over_phase)

        wide_col = _col(df, ["wides", "wide_runs"])
        df["_legal"] = True
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = False

        df["_dismissed"] = 0
        if dismissed_col and batter_col:
            df.loc[df[dismissed_col] == df[batter_col], "_dismissed"] = 1
        elif wicket_col:
            df["_dismissed"] = df[wicket_col].fillna(0).astype(int)

        grouped = (
            df.groupby([batter_col, "phase"])
            .agg(
                runs=(runs_col, "sum"),
                balls_faced=("_legal", "sum"),
                dismissals=("_dismissed", "sum"),
            )
            .reset_index()
            .rename(columns={batter_col: "batter"})
        )

        grouped["strike_rate"] = _safe_div(grouped["runs"] * 100, grouped["balls_faced"])
        grouped["average"] = _safe_div(grouped["runs"], grouped["dismissals"])

        cols = ["batter", "phase", "runs", "balls_faced", "strike_rate", "dismissals", "average"]
        return grouped[cols].sort_values(["batter", "phase"]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_batting_by_phase] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 5. compute_bowling_stats
# ---------------------------------------------------------------------------

def compute_bowling_stats(deliveries, matches):
    """Aggregated bowling stats grouped by bowler and season.

    Returns DataFrame with columns:
        bowler, season, matches, overs, wickets, runs_conceded, economy,
        average, strike_rate_bowling
    """
    try:
        runs_col = _col(deliveries, ["total_runs"])
        batsman_runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        extra_col = _col(deliveries, ["extra_runs", "extras"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissed_col = _col(deliveries, ["player_dismissed"])
        dismissal_kind_col = _col(deliveries, ["dismissal_kind"])

        if "bowler" not in deliveries.columns:
            warnings.warn("[compute_bowling_stats] 'bowler' column not found.")
            return pd.DataFrame()

        df = deliveries.copy()

        # Runs conceded by bowler: total_runs minus leg-byes and byes
        # Simplification: use total_runs or (batsman_runs + extras excluding
        # byes/legbyes). We'll use total_runs as a reasonable proxy unless
        # we can be more precise.
        bye_col = _col(df, ["byes", "bye_runs"])
        legbye_col = _col(df, ["legbyes", "legbye_runs"])
        if runs_col:
            df["_runs_conceded"] = df[runs_col].fillna(0)
            if bye_col:
                df["_runs_conceded"] -= df[bye_col].fillna(0)
            if legbye_col:
                df["_runs_conceded"] -= df[legbye_col].fillna(0)
        elif batsman_runs_col and extra_col:
            df["_runs_conceded"] = df[batsman_runs_col].fillna(0) + df[extra_col].fillna(0)
        else:
            warnings.warn("[compute_bowling_stats] Cannot determine runs conceded.")
            return pd.DataFrame()

        # Wickets: exclude run-outs (not credited to bowler)
        df["_wicket"] = 0
        if wicket_col:
            df["_wicket"] = df[wicket_col].fillna(0).astype(int)
        if dismissal_kind_col:
            df.loc[df[dismissal_kind_col].isin(["run out", "retired hurt", "retired out", "obstructing the field"]), "_wicket"] = 0

        # Legal deliveries (for overs calculation)
        wide_col = _col(df, ["wides", "wide_runs"])
        noball_col = _col(df, ["noballs", "noball_runs"])
        df["_legal"] = 1
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = 0
        if noball_col:
            df.loc[df[noball_col] > 0, "_legal"] = 0

        grouped = (
            df.groupby(["bowler", "season"])
            .agg(
                runs_conceded=("_runs_conceded", "sum"),
                wickets=("_wicket", "sum"),
                legal_balls=("_legal", "sum"),
            )
            .reset_index()
        )

        match_counts = (
            df.groupby(["bowler", "season"])["id"]
            .nunique()
            .reset_index()
            .rename(columns={"id": "matches"})
        )
        grouped = grouped.merge(match_counts, on=["bowler", "season"], how="left")

        grouped["overs"] = (grouped["legal_balls"] // 6) + (grouped["legal_balls"] % 6) / 10
        grouped["economy"] = _safe_div(grouped["runs_conceded"], grouped["legal_balls"] / 6)
        grouped["average"] = _safe_div(grouped["runs_conceded"], grouped["wickets"])
        grouped["strike_rate_bowling"] = _safe_div(grouped["legal_balls"], grouped["wickets"])

        cols = [
            "bowler", "season", "matches", "overs", "wickets",
            "runs_conceded", "economy", "average", "strike_rate_bowling",
        ]
        return grouped[cols].sort_values(["season", "wickets"], ascending=[True, False]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_bowling_stats] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 6. compute_bowling_by_phase
# ---------------------------------------------------------------------------

def compute_bowling_by_phase(deliveries):
    """Bowling stats split by phase (powerplay / middle / death).

    Returns DataFrame with columns:
        bowler, phase, overs, wickets, runs_conceded, economy, dot_ball_pct
    """
    try:
        runs_col = _col(deliveries, ["total_runs"])
        batsman_runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        extra_col = _col(deliveries, ["extra_runs", "extras"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissal_kind_col = _col(deliveries, ["dismissal_kind"])

        if "bowler" not in deliveries.columns or "over" not in deliveries.columns:
            warnings.warn("[compute_bowling_by_phase] Required columns not found.")
            return pd.DataFrame()

        df = deliveries.copy()
        df["phase"] = df["over"].apply(get_over_phase)

        bye_col = _col(df, ["byes", "bye_runs"])
        legbye_col = _col(df, ["legbyes", "legbye_runs"])
        if runs_col:
            df["_runs_conceded"] = df[runs_col].fillna(0)
            if bye_col:
                df["_runs_conceded"] -= df[bye_col].fillna(0)
            if legbye_col:
                df["_runs_conceded"] -= df[legbye_col].fillna(0)
        elif batsman_runs_col and extra_col:
            df["_runs_conceded"] = df[batsman_runs_col].fillna(0) + df[extra_col].fillna(0)
        else:
            warnings.warn("[compute_bowling_by_phase] Cannot determine runs conceded.")
            return pd.DataFrame()

        df["_wicket"] = 0
        if wicket_col:
            df["_wicket"] = df[wicket_col].fillna(0).astype(int)
        if dismissal_kind_col:
            df.loc[df[dismissal_kind_col].isin(["run out", "retired hurt", "retired out", "obstructing the field"]), "_wicket"] = 0

        wide_col = _col(df, ["wides", "wide_runs"])
        noball_col = _col(df, ["noballs", "noball_runs"])
        df["_legal"] = 1
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = 0
        if noball_col:
            df.loc[df[noball_col] > 0, "_legal"] = 0

        # Dot balls: legal deliveries where total runs off bowler = 0
        df["_dot"] = ((df["_runs_conceded"] == 0) & (df["_legal"] == 1)).astype(int)

        grouped = (
            df.groupby(["bowler", "phase"])
            .agg(
                runs_conceded=("_runs_conceded", "sum"),
                wickets=("_wicket", "sum"),
                legal_balls=("_legal", "sum"),
                dot_balls=("_dot", "sum"),
            )
            .reset_index()
        )

        grouped["overs"] = (grouped["legal_balls"] // 6) + (grouped["legal_balls"] % 6) / 10
        grouped["economy"] = _safe_div(grouped["runs_conceded"], grouped["legal_balls"] / 6)
        grouped["dot_ball_pct"] = _safe_div(grouped["dot_balls"] * 100, grouped["legal_balls"])

        cols = ["bowler", "phase", "overs", "wickets", "runs_conceded", "economy", "dot_ball_pct"]
        return grouped[cols].sort_values(["bowler", "phase"]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_bowling_by_phase] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 7. compute_venue_stats
# ---------------------------------------------------------------------------

def compute_venue_stats(deliveries, matches):
    """Per-venue aggregate statistics.

    Returns DataFrame with columns:
        venue, matches_played, avg_first_innings_score, avg_second_innings_score,
        avg_winning_score, chase_win_pct, highest_score, lowest_score
    """
    try:
        if "venue" not in matches.columns:
            warnings.warn("[compute_venue_stats] 'venue' column not found in matches.")
            return pd.DataFrame()

        runs_col = _col(deliveries, ["total_runs"])
        if runs_col is None:
            runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        if runs_col is None:
            warnings.warn("[compute_venue_stats] Cannot determine runs column.")
            return pd.DataFrame()

        # Innings totals
        merge_cols = ["id"]
        if "venue" not in deliveries.columns:
            del_with_venue = deliveries.merge(
                matches[["id", "venue"]].drop_duplicates(), on="id", how="left"
            )
        else:
            del_with_venue = deliveries.copy()

        innings_totals = (
            del_with_venue.groupby(["id", "inning", "venue"])[runs_col]
            .sum()
            .reset_index()
            .rename(columns={runs_col: "score"})
        )

        first = innings_totals[innings_totals["inning"] == 1]
        second = innings_totals[innings_totals["inning"] == 2]

        venue_first = first.groupby("venue")["score"].agg(
            avg_first_innings_score="mean", highest_score="max", lowest_score="min"
        ).reset_index()

        venue_second = second.groupby("venue")["score"].agg(
            avg_second_innings_score="mean"
        ).reset_index()

        # Matches per venue
        matches_per_venue = (
            matches.groupby("venue")["id"]
            .nunique()
            .reset_index()
            .rename(columns={"id": "matches_played"})
        )

        # Winning scores & chase win pct
        winner_col = _col(matches, ["winner", "Winner"])
        toss_decision_col = _col(matches, ["toss_decision", "TossDecision"])

        result = matches_per_venue.merge(venue_first, on="venue", how="left")
        result = result.merge(venue_second, on="venue", how="left")

        if winner_col and toss_decision_col:
            # Determine which innings the winner batted in
            m = matches.copy()
            m["_winner_batted_first"] = (
                ((m[toss_decision_col] == "bat") & (m[winner_col] == m["toss_winner"])) |
                ((m[toss_decision_col] == "field") & (m[winner_col] != m["toss_winner"]))
            )
            m["_chase_win"] = ~m["_winner_batted_first"] & m[winner_col].notna()
            m["_has_winner"] = m[winner_col].notna() & (m[winner_col] != "")

            chase_stats = (
                m[m["_has_winner"]]
                .groupby("venue")
                .agg(chase_wins=("_chase_win", "sum"), total_decided=("_has_winner", "sum"))
                .reset_index()
            )
            chase_stats["chase_win_pct"] = _safe_div(chase_stats["chase_wins"] * 100, chase_stats["total_decided"])
            result = result.merge(chase_stats[["venue", "chase_win_pct"]], on="venue", how="left")

            # Average winning score (first innings of winner)
            winner_first = m[m["_winner_batted_first"] & m["_has_winner"]][["id", "venue"]]
            winning_scores = winner_first.merge(first[["id", "score"]], on="id", how="inner")
            winner_second = m[~m["_winner_batted_first"] & m["_has_winner"]][["id", "venue"]]
            winning_scores_2 = winner_second.merge(second[["id", "score"]], on="id", how="inner")
            all_winning = pd.concat([winning_scores, winning_scores_2], ignore_index=True)
            avg_winning = all_winning.groupby("venue")["score"].mean().reset_index().rename(columns={"score": "avg_winning_score"})
            result = result.merge(avg_winning, on="venue", how="left")
        else:
            result["chase_win_pct"] = np.nan
            result["avg_winning_score"] = np.nan

        cols = [
            "venue", "matches_played", "avg_first_innings_score",
            "avg_second_innings_score", "avg_winning_score", "chase_win_pct",
            "highest_score", "lowest_score",
        ]
        for c in cols:
            if c not in result.columns:
                result[c] = np.nan
        return result[cols].sort_values("matches_played", ascending=False).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_venue_stats] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 8. compute_team_stats
# ---------------------------------------------------------------------------

def compute_team_stats(matches):
    """Per-team per-season win/loss statistics.

    Returns DataFrame with columns:
        team, season, matches, wins, losses, win_pct, bat_first_wins, chase_wins
    """
    try:
        winner_col = _col(matches, ["winner", "Winner"])
        toss_decision_col = _col(matches, ["toss_decision", "TossDecision"])

        if winner_col is None:
            warnings.warn("[compute_team_stats] 'winner' column not found.")
            return pd.DataFrame()

        m = matches.copy()

        # Build a row per team per match
        rows = []
        for _, row in m.iterrows():
            season = row.get("season", np.nan)
            winner = row.get(winner_col)
            toss_dec = row.get(toss_decision_col, "")
            toss_winner = row.get("toss_winner", "")

            for team_col_name in ["team1", "team2"]:
                team = row.get(team_col_name)
                if pd.isna(team):
                    continue
                won = 1 if team == winner else 0
                lost = 1 if (winner is not None and not pd.isna(winner) and winner != "" and team != winner) else 0

                bat_first_win = 0
                chase_win = 0
                if won:
                    winner_batted_first = (
                        (toss_dec == "bat" and winner == toss_winner) or
                        (toss_dec == "field" and winner != toss_winner)
                    )
                    if winner_batted_first:
                        bat_first_win = 1
                    else:
                        chase_win = 1

                rows.append({
                    "team": team,
                    "season": season,
                    "won": won,
                    "lost": lost,
                    "bat_first_win": bat_first_win,
                    "chase_win": chase_win,
                })

        df = pd.DataFrame(rows)
        grouped = (
            df.groupby(["team", "season"])
            .agg(
                matches=("won", "size"),
                wins=("won", "sum"),
                losses=("lost", "sum"),
                bat_first_wins=("bat_first_win", "sum"),
                chase_wins=("chase_win", "sum"),
            )
            .reset_index()
        )
        grouped["win_pct"] = _safe_div(grouped["wins"] * 100, grouped["matches"])

        cols = ["team", "season", "matches", "wins", "losses", "win_pct", "bat_first_wins", "chase_wins"]
        return grouped[cols].sort_values(["season", "win_pct"], ascending=[True, False]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_team_stats] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 9. compute_head_to_head
# ---------------------------------------------------------------------------

def compute_head_to_head(deliveries):
    """Batter vs bowler head-to-head matchup stats.

    Only includes matchups with >= 10 balls faced.

    Returns DataFrame with columns:
        batter, bowler, balls_faced, runs, dismissals, strike_rate, dot_ball_pct
    """
    try:
        batter_col = _col(deliveries, ["batter", "batsman"])
        runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissed_col = _col(deliveries, ["player_dismissed"])

        if batter_col is None or runs_col is None or "bowler" not in deliveries.columns:
            warnings.warn("[compute_head_to_head] Required columns not found.")
            return pd.DataFrame()

        df = deliveries.copy()

        wide_col = _col(df, ["wides", "wide_runs"])
        df["_legal"] = 1
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = 0

        df["_dismissed"] = 0
        if dismissed_col and batter_col:
            df.loc[df[dismissed_col] == df[batter_col], "_dismissed"] = 1
        elif wicket_col:
            df["_dismissed"] = df[wicket_col].fillna(0).astype(int)

        df["_dot"] = ((df[runs_col] == 0) & (df["_legal"] == 1)).astype(int)

        grouped = (
            df.groupby([batter_col, "bowler"])
            .agg(
                balls_faced=("_legal", "sum"),
                runs=(runs_col, "sum"),
                dismissals=("_dismissed", "sum"),
                dot_balls=("_dot", "sum"),
            )
            .reset_index()
            .rename(columns={batter_col: "batter"})
        )

        # Filter: at least 10 balls faced
        grouped = grouped[grouped["balls_faced"] >= 10].copy()

        grouped["strike_rate"] = _safe_div(grouped["runs"] * 100, grouped["balls_faced"])
        grouped["dot_ball_pct"] = _safe_div(grouped["dot_balls"] * 100, grouped["balls_faced"])

        cols = ["batter", "bowler", "balls_faced", "runs", "dismissals", "strike_rate", "dot_ball_pct"]
        return grouped[cols].sort_values(["batter", "bowler"]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_head_to_head] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 10. compute_season_summary
# ---------------------------------------------------------------------------

def compute_season_summary(deliveries, matches):
    """High-level per-season summary.

    Returns DataFrame with columns:
        season, total_matches, total_runs, avg_score, most_runs_player,
        most_wickets_player, highest_score
    """
    try:
        runs_col = _col(deliveries, ["total_runs"])
        batsman_runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissal_kind_col = _col(deliveries, ["dismissal_kind"])
        batter_col = _col(deliveries, ["batter", "batsman"])

        if "season" not in deliveries.columns:
            warnings.warn("[compute_season_summary] 'season' column not found.")
            return pd.DataFrame()

        df = deliveries.copy()

        # Total matches per season
        total_matches = (
            matches.groupby("season")["id"]
            .nunique()
            .reset_index()
            .rename(columns={"id": "total_matches"})
        )

        # Total runs per season
        score_col = runs_col if runs_col else batsman_runs_col
        total_runs = (
            df.groupby("season")[score_col]
            .sum()
            .reset_index()
            .rename(columns={score_col: "total_runs"})
        )

        # Average innings score
        innings_scores = (
            df.groupby(["id", "inning", "season"])[score_col]
            .sum()
            .reset_index()
            .rename(columns={score_col: "score"})
        )
        avg_score = (
            innings_scores.groupby("season")["score"]
            .mean()
            .reset_index()
            .rename(columns={"score": "avg_score"})
        )

        # Highest innings score per season
        highest = (
            innings_scores.groupby("season")["score"]
            .max()
            .reset_index()
            .rename(columns={"score": "highest_score"})
        )

        # Most runs player per season
        if batsman_runs_col and batter_col:
            batter_season = (
                df.groupby([batter_col, "season"])[batsman_runs_col]
                .sum()
                .reset_index()
                .rename(columns={batsman_runs_col: "total_bat_runs"})
            )
            idx = batter_season.groupby("season")["total_bat_runs"].idxmax()
            most_runs = batter_season.loc[idx, ["season", batter_col]].rename(columns={batter_col: "most_runs_player"})
        else:
            most_runs = pd.DataFrame(columns=["season", "most_runs_player"])

        # Most wickets player per season
        if wicket_col:
            df["_bw"] = df[wicket_col].fillna(0).astype(int)
            if dismissal_kind_col:
                df.loc[df[dismissal_kind_col].isin(["run out", "retired hurt", "retired out", "obstructing the field"]), "_bw"] = 0
            bowler_season = (
                df.groupby(["bowler", "season"])["_bw"]
                .sum()
                .reset_index()
                .rename(columns={"_bw": "total_wickets"})
            )
            idx_w = bowler_season.groupby("season")["total_wickets"].idxmax()
            most_wickets = bowler_season.loc[idx_w, ["season", "bowler"]].rename(columns={"bowler": "most_wickets_player"})
        else:
            most_wickets = pd.DataFrame(columns=["season", "most_wickets_player"])

        result = total_matches.merge(total_runs, on="season", how="left")
        result = result.merge(avg_score, on="season", how="left")
        result = result.merge(most_runs, on="season", how="left")
        result = result.merge(most_wickets, on="season", how="left")
        result = result.merge(highest, on="season", how="left")

        cols = [
            "season", "total_matches", "total_runs", "avg_score",
            "most_runs_player", "most_wickets_player", "highest_score",
        ]
        for c in cols:
            if c not in result.columns:
                result[c] = np.nan
        return result[cols].sort_values("season").reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_season_summary] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 11. compute_batting_by_venue
# ---------------------------------------------------------------------------

def compute_batting_by_venue(deliveries, matches):
    """Batting stats split by venue.

    Returns DataFrame with columns:
        batter, venue, innings, runs, average, strike_rate
    """
    try:
        batter_col = _col(deliveries, ["batter", "batsman"])
        runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        dismissed_col = _col(deliveries, ["player_dismissed"])
        wicket_col = _col(deliveries, ["is_wicket"])

        if batter_col is None or runs_col is None:
            warnings.warn("[compute_batting_by_venue] Required columns not found.")
            return pd.DataFrame()

        df = deliveries.copy()
        if "venue" not in df.columns:
            if "id" in df.columns and "venue" in matches.columns:
                df = df.merge(matches[["id", "venue"]].drop_duplicates(), on="id", how="left")
            else:
                warnings.warn("[compute_batting_by_venue] Cannot determine venue.")
                return pd.DataFrame()

        wide_col = _col(df, ["wides", "wide_runs"])
        df["_legal"] = 1
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = 0

        df["_dismissed"] = 0
        if dismissed_col and batter_col:
            df.loc[df[dismissed_col] == df[batter_col], "_dismissed"] = 1
        elif wicket_col:
            df["_dismissed"] = df[wicket_col].fillna(0).astype(int)

        # Innings count: unique (match, inning) per batter per venue
        innings_count = (
            df.groupby([batter_col, "venue"])
            .apply(lambda g: g[["id", "inning"]].drop_duplicates().shape[0])
            .reset_index(name="innings")
        )

        grouped = (
            df.groupby([batter_col, "venue"])
            .agg(
                runs=(runs_col, "sum"),
                balls_faced=("_legal", "sum"),
                dismissals=("_dismissed", "sum"),
            )
            .reset_index()
        )

        grouped = grouped.merge(innings_count, on=[batter_col, "venue"], how="left")
        grouped["average"] = _safe_div(grouped["runs"], grouped["dismissals"])
        grouped["strike_rate"] = _safe_div(grouped["runs"] * 100, grouped["balls_faced"])

        grouped = grouped.rename(columns={batter_col: "batter"})
        cols = ["batter", "venue", "innings", "runs", "average", "strike_rate"]
        return grouped[cols].sort_values(["batter", "venue"]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_batting_by_venue] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 12. compute_bowling_by_venue
# ---------------------------------------------------------------------------

def compute_bowling_by_venue(deliveries, matches):
    """Bowling stats split by venue.

    Returns DataFrame with columns:
        bowler, venue, matches, overs, wickets, economy
    """
    try:
        runs_col = _col(deliveries, ["total_runs"])
        batsman_runs_col = _col(deliveries, ["batsman_runs", "runs_off_bat"])
        extra_col = _col(deliveries, ["extra_runs", "extras"])
        wicket_col = _col(deliveries, ["is_wicket"])
        dismissal_kind_col = _col(deliveries, ["dismissal_kind"])

        if "bowler" not in deliveries.columns:
            warnings.warn("[compute_bowling_by_venue] 'bowler' column not found.")
            return pd.DataFrame()

        df = deliveries.copy()
        if "venue" not in df.columns:
            if "id" in df.columns and "venue" in matches.columns:
                df = df.merge(matches[["id", "venue"]].drop_duplicates(), on="id", how="left")
            else:
                warnings.warn("[compute_bowling_by_venue] Cannot determine venue.")
                return pd.DataFrame()

        bye_col = _col(df, ["byes", "bye_runs"])
        legbye_col = _col(df, ["legbyes", "legbye_runs"])
        if runs_col:
            df["_runs_conceded"] = df[runs_col].fillna(0)
            if bye_col:
                df["_runs_conceded"] -= df[bye_col].fillna(0)
            if legbye_col:
                df["_runs_conceded"] -= df[legbye_col].fillna(0)
        elif batsman_runs_col and extra_col:
            df["_runs_conceded"] = df[batsman_runs_col].fillna(0) + df[extra_col].fillna(0)
        else:
            warnings.warn("[compute_bowling_by_venue] Cannot determine runs conceded.")
            return pd.DataFrame()

        df["_wicket"] = 0
        if wicket_col:
            df["_wicket"] = df[wicket_col].fillna(0).astype(int)
        if dismissal_kind_col:
            df.loc[df[dismissal_kind_col].isin(["run out", "retired hurt", "retired out", "obstructing the field"]), "_wicket"] = 0

        wide_col = _col(df, ["wides", "wide_runs"])
        noball_col = _col(df, ["noballs", "noball_runs"])
        df["_legal"] = 1
        if wide_col:
            df.loc[df[wide_col] > 0, "_legal"] = 0
        if noball_col:
            df.loc[df[noball_col] > 0, "_legal"] = 0

        match_counts = (
            df.groupby(["bowler", "venue"])["id"]
            .nunique()
            .reset_index()
            .rename(columns={"id": "matches"})
        )

        grouped = (
            df.groupby(["bowler", "venue"])
            .agg(
                runs_conceded=("_runs_conceded", "sum"),
                wickets=("_wicket", "sum"),
                legal_balls=("_legal", "sum"),
            )
            .reset_index()
        )

        grouped = grouped.merge(match_counts, on=["bowler", "venue"], how="left")
        grouped["overs"] = (grouped["legal_balls"] // 6) + (grouped["legal_balls"] % 6) / 10
        grouped["economy"] = _safe_div(grouped["runs_conceded"], grouped["legal_balls"] / 6)

        cols = ["bowler", "venue", "matches", "overs", "wickets", "economy"]
        return grouped[cols].sort_values(["bowler", "venue"]).reset_index(drop=True)

    except Exception as e:
        warnings.warn(f"[compute_bowling_by_venue] Error: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# 13. main
# ---------------------------------------------------------------------------

def main():
    """Run all stat computations and save results to data/processed/."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, "data")
    output_dir = os.path.join(data_dir, "processed")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("IPL Stats Computation Pipeline")
    print("=" * 60)

    matches, deliveries = load_data(data_dir)

    computations = [
        ("batting_stats", compute_batting_stats, (deliveries, matches)),
        ("batting_by_phase", compute_batting_by_phase, (deliveries,)),
        ("bowling_stats", compute_bowling_stats, (deliveries, matches)),
        ("bowling_by_phase", compute_bowling_by_phase, (deliveries,)),
        ("venue_stats", compute_venue_stats, (deliveries, matches)),
        ("team_stats", compute_team_stats, (matches,)),
        ("head_to_head", compute_head_to_head, (deliveries,)),
        ("season_summary", compute_season_summary, (deliveries, matches)),
        ("batting_by_venue", compute_batting_by_venue, (deliveries, matches)),
        ("bowling_by_venue", compute_bowling_by_venue, (deliveries, matches)),
    ]

    saved = []
    for name, func, args in computations:
        print(f"\nComputing {name}...")
        try:
            result = func(*args)
            if result is not None and not result.empty:
                out_path = os.path.join(output_dir, f"{name}.csv")
                result.to_csv(out_path, index=False)
                saved.append((name, out_path, len(result)))
                print(f"  -> Saved {len(result)} rows to {out_path}")
            else:
                print(f"  -> No data produced for {name}.")
        except Exception as e:
            print(f"  -> ERROR computing {name}: {e}")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for name, path, rows in saved:
        print(f"  {name:25s} : {rows:>8,} rows  ->  {path}")
    print(f"\nTotal files saved: {len(saved)}")
    print("Done.")


if __name__ == "__main__":
    main()
