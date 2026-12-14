import os
import requests
from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from tavily import TavilyClient
import logfire

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FOOTBALL_API_KEY = os.getenv("FOOTBALL_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

if not FOOTBALL_API_KEY:
    raise ValueError("FOOTBALL_API_KEY is missing from .env")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is missing from .env")

logfire.configure()
logfire.instrument_pydantic_ai()

model = OpenAIChatModel(
    "openai/gpt-oss-120b",
    provider=OpenAIProvider(
        base_url="https://api.groq.com/openai/v1",
        api_key=GROQ_API_KEY
    )
)

tavily_client = TavilyClient(
    api_key=TAVILY_API_KEY
)

agent = Agent(
    model,
    instructions="""
You are an AI Football Assistant.

Answer football questions clearly, accurately, and naturally.

For current football information, use the football tools first.

API-Football is the primary source for:
- Premier League standings
- Team standings
- Live matches
- Recent results
- Upcoming matches
- Fixtures
- Team information

If an API-Football tool returns no data, an empty result, incomplete information, an API error, or information insufficient to answer the question, use the web_search tool.

API-Football returning no data does NOT mean that the event does not exist.

Never say that a match does not exist only because API-Football returned no result.

When using web_search:
- Search specifically for the information requested.
- Prefer recent and reliable football sources.
- Use multiple search results when useful.
- Do not invent information.
- If the search results cannot verify the information, clearly say that it could not be verified.
- When information comes from web search, mention that it was verified using web sources.

Premier League league ID = 39.
2026/27 Premier League season = 2026.

For football rules and general football knowledge, answer directly when possible.

Never fabricate current football data.
"""
)


def api_football_request(endpoint, params=None):
    try:
        response = requests.get(
            f"https://v3.football.api-sports.io/{endpoint}",
            headers={
                "x-apisports-key": FOOTBALL_API_KEY
            },
            params=params or {},
            timeout=20
        )

        if response.status_code != 200:
            return None

        return response.json()

    except Exception:
        return None


@agent.tool(strict=False)
def web_search(ctx: RunContext, query: str) -> str:
    try:
        response = tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=5
        )

        results = response.get("results", [])

        if not results:
            return "No useful web search results were found."

        output = []

        for result in results:
            title = result.get("title", "No title")
            url = result.get("url", "")
            content = result.get("content", "")

            output.append(
                f"TITLE: {title}\n"
                f"URL: {url}\n"
                f"CONTENT: {content}\n"
            )

        return "\n".join(output)

    except Exception as e:
        return f"Web search failed: {str(e)}"


@agent.tool(strict=False)
def football_rule(ctx: RunContext, question: str) -> str:
    rules = {
        "offside": "A player is in an offside position if they are nearer to the opponents' goal line than both the ball and the second-last opponent when the ball is played to them, subject to the Laws of the Game.",
        "penalty": "A penalty kick is awarded when a player commits a direct-free-kick offence inside their own penalty area.",
        "corner": "A corner kick is awarded when the ball completely crosses the goal line, last touched by a defending player, without a goal being scored.",
        "yellow card": "A yellow card is a caution issued for offences such as unsporting behaviour, dissent, delaying the restart, or persistent offences.",
        "red card": "A red card sends a player off and can be issued for serious foul play, violent conduct, denying a clear goal-scoring opportunity in certain situations, or receiving a second yellow card."
    }

    question_lower = question.lower()

    for key, answer in rules.items():
        if key in question_lower:
            return answer

    return "Please ask me about a specific football rule such as offside, penalties, corners, yellow cards, or red cards."


@agent.tool(strict=False)
def get_live_matches(ctx: RunContext) -> str:
    data = api_football_request(
        "fixtures",
        {
            "live": "all"
        }
    )

    if not data:
        return "API-Football could not retrieve live matches. Use web_search to verify current live matches."

    fixtures = data.get("response", [])

    if not fixtures:
        return "API-Football returned no live matches. Use web_search if verification is needed."

    results = []

    for fixture in fixtures[:20]:
        teams = fixture.get("teams", {})
        goals = fixture.get("goals", {})
        league = fixture.get("league", {})
        status = fixture.get("fixture", {}).get("status", {})

        home = teams.get("home", {}).get("name", "Unknown")
        away = teams.get("away", {}).get("name", "Unknown")
        home_goals = goals.get("home")
        away_goals = goals.get("away")
        league_name = league.get("name", "Unknown")
        elapsed = status.get("elapsed")

        results.append(
            f"{home} {home_goals}-{away_goals} {away} | "
            f"{league_name} | {elapsed or 0}'"
        )

    return "\n".join(results)


@agent.tool(strict=False)
def get_league_standings(
    ctx: RunContext,
    league: str = "Premier League"
) -> str:
    data = api_football_request(
        "standings",
        {
            "league": 39,
            "season": 2026
        }
    )

    if not data:
        return "API-Football could not retrieve Premier League standings. Use web_search to verify the current standings."

    response = data.get("response", [])

    if not response:
        return "API-Football returned no Premier League standings. Use web_search to verify the current standings."

    standings = response[0].get("league", {}).get("standings", [])

    if not standings:
        return "No Premier League standings were returned by API-Football. Use web_search to verify."

    rows = standings[0]
    result = []

    for team in rows:
        rank = team.get("rank")
        name = team.get("team", {}).get("name", "Unknown")
        points = team.get("points", 0)
        played = team.get("all", {}).get("played", 0)
        wins = team.get("all", {}).get("win", 0)
        draws = team.get("all", {}).get("draw", 0)
        losses = team.get("all", {}).get("lose", 0)
        goals_for = team.get("all", {}).get("goals", {}).get("for", 0)
        goals_against = team.get("all", {}).get("goals", {}).get("against", 0)
        goal_diff = team.get("goalsDiff", 0)

        result.append(
            f"{rank}. {name} | "
            f"P: {played} | "
            f"W: {wins} | "
            f"D: {draws} | "
            f"L: {losses} | "
            f"GF: {goals_for} | "
            f"GA: {goals_against} | "
            f"GD: {goal_diff} | "
            f"Points: {points}"
        )

    return "\n".join(result)


@agent.tool(strict=False)
def get_latest_results(
    ctx: RunContext,
    team_name: str = ""
) -> str:
    if team_name:
        team_data = api_football_request(
            "teams",
            {
                "search": team_name
            }
        )

        if not team_data:
            return f"API-Football could not search for {team_name}. Use web_search to verify the latest result."

        teams = team_data.get("response", [])

        if not teams:
            return f"API-Football could not find {team_name}. Use web_search to verify the latest result."

        team_id = teams[0].get("team", {}).get("id")

        if not team_id:
            return f"API-Football did not provide a team ID for {team_name}. Use web_search to verify the latest result."

        data = api_football_request(
            "fixtures",
            {
                "team": team_id,
                "season": 2026,
                "last": 5
            }
        )
    else:
        data = api_football_request(
            "fixtures",
            {
                "league": 39,
                "season": 2026,
                "last": 10
            }
        )

    if not data:
        return "API-Football did not return fixture data. Use web_search to verify the latest result."

    fixtures = data.get("response", [])

    if not fixtures:
        return "API-Football returned no fixtures for this request. This does NOT necessarily mean that no match exists. Use web_search to verify the information."

    results = []

    for fixture in fixtures:
        teams = fixture.get("teams", {})
        goals = fixture.get("goals", {})
        fixture_info = fixture.get("fixture", {})
        status = fixture_info.get("status", {}).get("short", "")

        home = teams.get("home", {}).get("name", "Unknown")
        away = teams.get("away", {}).get("name", "Unknown")
        home_goals = goals.get("home")
        away_goals = goals.get("away")
        date = fixture_info.get("date", "")[:10]

        if status in ["FT", "AET", "PEN"]:
            results.append(
                f"{date} | {home} {home_goals}-{away_goals} {away}"
            )

    if not results:
        return "API-Football did not return a completed result. Use web_search to verify the latest result."

    return "\n".join(results)


@agent.tool(strict=False)
def get_upcoming_matches(ctx: RunContext) -> str:
    data = api_football_request(
        "fixtures",
        {
            "league": 39,
            "season": 2026,
            "next": 10
        }
    )

    if not data:
        return "API-Football could not retrieve upcoming matches. Use web_search to verify the fixtures."

    fixtures = data.get("response", [])

    if not fixtures:
        return "API-Football returned no upcoming matches. Use web_search to verify the current fixtures."

    results = []

    for fixture in fixtures:
        teams = fixture.get("teams", {})
        fixture_info = fixture.get("fixture", {})
        date = fixture_info.get("date", "")[:16].replace("T", " ")

        home = teams.get("home", {}).get("name", "Unknown")
        away = teams.get("away", {}).get("name", "Unknown")

        results.append(
            f"{date} | {home} vs {away}"
        )

    return "\n".join(results)


@agent.tool(strict=False)
def search_team(
    ctx: RunContext,
    team_name: str
) -> str:
    data = api_football_request(
        "teams",
        {
            "search": team_name
        }
    )

    if not data:
        return f"API-Football could not search for {team_name}. Use web_search if current information is required."

    teams = data.get("response", [])

    if not teams:
        return f"No team was found for {team_name} using API-Football. Use web_search if necessary."

    results = []

    for item in teams[:5]:
        team = item.get("team", {})
        name = team.get("name", "Unknown")
        country = team.get("country", "Unknown")
        founded = team.get("founded", "Unknown")

        results.append(
            f"{name} | Country: {country} | Founded: {founded}"
        )

    return "\n".join(results)