"""
Prompt templates for generating IPL cricket analyst Q&A pairs.

Contains 10 templates covering different aspects of IPL analysis,
each designed to produce natural instruction-response pairs for
fine-tuning via OpenAI.
"""

SYSTEM_PROMPT = (
    "You are an expert IPL cricket analyst. Generate a natural question-answer "
    "pair based on the provided stats. The answer should be opinionated, cite "
    "specific numbers, and sound like a knowledgeable cricket pundit \u2014 not a "
    "Wikipedia article. Keep answers to 3-5 sentences. Use cricket terminology "
    "naturally."
)

OUTPUT_FORMAT = (
    '\n\nRespond with a JSON object: {"instruction": "<natural question>", '
    '"response": "<analyst answer>"}\n'
    "The question should sound like a real person asking, not robotic. "
    "Vary question phrasing."
)

TEMPLATES = {
    "player_phase_batting": {
        "name": "player_phase_batting",
        "description": "Analyze a batter's performance in a specific phase (powerplay, middle, death)",
        "prompt_template": (
            "Given these batting stats for {player_name} in the {phase} phase:\n"
            "- Runs: {runs}, Balls: {balls}, Strike Rate: {strike_rate}\n"
            "- Average: {average}, Dismissals: {dismissals}\n"
            "- Fours: {fours}, Sixes: {sixes}\n"
            "- League average SR in {phase}: {league_avg_sr}\n\n"
            "Generate a Q&A pair analyzing this player's performance in this phase. "
            "Compare to league average."
        ),
        "required_stats": [
            "player_name", "phase", "runs", "balls", "strike_rate",
            "average", "dismissals", "fours", "sixes", "league_avg_sr",
        ],
    },
    "player_phase_bowling": {
        "name": "player_phase_bowling",
        "description": "Analyze a bowler's effectiveness in a specific phase",
        "prompt_template": (
            "Given these bowling stats for {player_name} in the {phase} phase:\n"
            "- Overs: {overs}, Wickets: {wickets}, Runs conceded: {runs_conceded}\n"
            "- Economy: {economy}, Dot ball %: {dot_ball_pct}\n"
            "- League average economy in {phase}: {league_avg_economy}\n\n"
            "Generate a Q&A pair analyzing this bowler's effectiveness in this phase."
        ),
        "required_stats": [
            "player_name", "phase", "overs", "wickets", "runs_conceded",
            "economy", "dot_ball_pct", "league_avg_economy",
        ],
    },
    "venue_analysis": {
        "name": "venue_analysis",
        "description": "Analyze venue characteristics and strategy implications",
        "prompt_template": (
            "Given these stats for {venue}:\n"
            "- Matches played: {matches_played}\n"
            "- Avg 1st innings score: {avg_first_innings}\n"
            "- Avg 2nd innings score: {avg_second_innings}\n"
            "- Chase win %: {chase_win_pct}\n"
            "- Highest score: {highest_score}, Lowest score: {lowest_score}\n\n"
            "Generate a Q&A pair about strategy at this venue."
        ),
        "required_stats": [
            "venue", "matches_played", "avg_first_innings",
            "avg_second_innings", "chase_win_pct", "highest_score",
            "lowest_score",
        ],
    },
    "player_retention": {
        "name": "player_retention",
        "description": "Analyze whether a team should retain a specific player",
        "prompt_template": (
            "Given these stats for {player_name} ({role}, age {age}, team {team}):\n"
            "- Last 3 seasons: {recent_stats}\n"
            "- Estimated retention cost: \u20b9{cost} crore\n"
            "- Role importance for team: {role_importance}\n\n"
            "Generate a Q&A pair about whether this team should retain this player."
        ),
        "required_stats": [
            "player_name", "role", "age", "team", "recent_stats",
            "cost", "role_importance",
        ],
    },
    "player_comparison": {
        "name": "player_comparison",
        "description": "Compare two players in a given context and pick a winner",
        "prompt_template": (
            "Compare these two players in {context}:\n\n"
            "Player A - {player_a}:\n{stats_a}\n\n"
            "Player B - {player_b}:\n{stats_b}\n\n"
            "Generate a Q&A pair comparing these two players. "
            "Pick a winner and explain why."
        ),
        "required_stats": [
            "context", "player_a", "stats_a", "player_b", "stats_b",
        ],
    },
    "historical_records": {
        "name": "historical_records",
        "description": "Discuss IPL records and their significance",
        "prompt_template": (
            "Given these IPL records for {category}:\n"
            "{records}\n\n"
            "Generate a Q&A pair about these records. "
            "Add context about why these records matter."
        ),
        "required_stats": ["category", "records"],
    },
    "tactical_decision": {
        "name": "tactical_decision",
        "description": "Analyze toss decisions and match tactics at a venue",
        "prompt_template": (
            "Match situation at {venue}:\n"
            "- Toss won by: {team}\n"
            "- Conditions: {conditions}\n"
            "- Bat first win % here: {bat_first_pct}\n"
            "- Chase win % here: {chase_pct}\n"
            "- {team}'s record batting first: {bat_first_record}\n"
            "- {team}'s record chasing: {chase_record}\n\n"
            "Generate a Q&A pair about what the team should do after winning the toss."
        ),
        "required_stats": [
            "venue", "team", "conditions", "bat_first_pct", "chase_pct",
            "bat_first_record", "chase_record",
        ],
    },
    "team_weakness": {
        "name": "team_weakness",
        "description": "Identify and analyze a team's biggest weakness in a season",
        "prompt_template": (
            "Given {team}'s stats for IPL {season}:\n"
            "- Overall record: {record}\n"
            "- Powerplay run rate: {pp_rr} (league avg: {league_pp_rr})\n"
            "- Death over economy: {death_economy} (league avg: {league_death_economy})\n"
            "- Chase win %: {chase_pct}\n"
            "- Key missing areas: {weaknesses}\n\n"
            "Generate a Q&A pair analyzing this team's biggest weakness."
        ),
        "required_stats": [
            "team", "season", "record", "pp_rr", "league_pp_rr",
            "death_economy", "league_death_economy", "chase_pct",
            "weaknesses",
        ],
    },
    "season_review": {
        "name": "season_review",
        "description": "Review a player's performance across an IPL season",
        "prompt_template": (
            "Given {player_name}'s IPL {season} stats:\n"
            "- Matches: {matches}, Runs: {runs}, Avg: {average}, SR: {strike_rate}\n"
            "- Or Wickets: {wickets}, Economy: {economy}\n"
            "- Key performances: {highlights}\n"
            "- Previous season comparison: {prev_season}\n\n"
            "Generate a Q&A pair reviewing this player's season."
        ),
        "required_stats": [
            "player_name", "season", "matches", "runs", "average",
            "strike_rate", "wickets", "economy", "highlights", "prev_season",
        ],
    },
    "head_to_head": {
        "name": "head_to_head",
        "description": "Analyze the matchup between a specific batter and bowler",
        "prompt_template": (
            "Head-to-head stats between {batter} and {bowler}:\n"
            "- Balls faced: {balls}, Runs: {runs}, Dismissals: {dismissals}\n"
            "- Strike Rate: {strike_rate}, Dot ball %: {dot_ball_pct}\n\n"
            "Generate a Q&A pair analyzing this matchup."
        ),
        "required_stats": [
            "batter", "bowler", "balls", "runs", "dismissals",
            "strike_rate", "dot_ball_pct",
        ],
    },
}


def get_template(name):
    """Return the template dict for the given template name.

    Args:
        name: One of the keys in TEMPLATES (e.g. "player_phase_batting").

    Returns:
        dict with keys: name, description, prompt_template, required_stats.

    Raises:
        KeyError: If the template name is not found.
    """
    if name not in TEMPLATES:
        available = ", ".join(sorted(TEMPLATES.keys()))
        raise KeyError(
            f"Template '{name}' not found. Available templates: {available}"
        )
    return TEMPLATES[name]


def format_prompt(template_name, **stats):
    """Format a prompt template with the provided stats and return an API-ready dict.

    Args:
        template_name: One of the keys in TEMPLATES.
        **stats: Keyword arguments matching the template's {placeholders}.

    Returns:
        dict with "system" and "user" keys, ready for an OpenAI chat completion call.

    Raises:
        KeyError: If the template name is not found.
        KeyError: If a required stat is missing from the provided kwargs.
    """
    template = get_template(template_name)

    missing = [key for key in template["required_stats"] if key not in stats]
    if missing:
        raise KeyError(
            f"Missing required stats for '{template_name}': {', '.join(missing)}"
        )

    user_prompt = template["prompt_template"].format(**stats) + OUTPUT_FORMAT

    return {
        "system": SYSTEM_PROMPT,
        "user": user_prompt,
    }
