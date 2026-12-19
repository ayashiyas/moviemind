"""
Check that your TMDB credentials work. Run:   python check_tmdb.py

It prints which credential type was found and whether TMDB answered.
It never prints the credential itself.
"""
import sys

from src import tmdb


def main() -> int:
    creds = tmdb.get_credentials()
    if not creds.configured:
        print("No TMDB credentials found.")
        print("1) Copy .env.example to .env     (CMD: copy .env.example .env)")
        print("2) Put your API key OR read access token into .env, then run this again.")
        return 1
    print(f"Credential type found: {creds.kind}")
    try:
        page = tmdb.get_client().popular_movies()
    except tmdb.TMDBError as err:
        print(f"FAILED ({err.kind}): {err.message}")
        return 1
    first = page["results"][0]["title"] if page["results"] else "n/a"
    print(f"OK - TMDB answered with {len(page['results'])} popular movies (first: {first}).")
    print("This product uses TMDB and the TMDB APIs but is not endorsed, certified, or otherwise approved by TMDB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
