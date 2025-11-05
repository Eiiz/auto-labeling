"""
GitHub Repository Lister
========================
Lists all repositories from your GitHub account using the GitHub API.

Requirements:
    pip install requests PyGithub

Usage:
    python list_github_repos.py
    
    Or set GITHUB_TOKEN environment variable:
    set GITHUB_TOKEN=your_token_here
    python list_github_repos.py
"""

import os
import sys
from typing import List, Dict, Optional

# Fix Windows encoding issues
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Try to use PyGithub first (more user-friendly)
try:
    from github import Github
    USE_PYGITHUB = True
except ImportError:
    USE_PYGITHUB = False
    try:
        import requests
        USE_REQUESTS = True
    except ImportError:
        USE_REQUESTS = False


class Colors:
    """ANSI color codes"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text):
    """Print formatted header"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*70}")
    print(f"{text:^70}")
    print(f"{'='*70}{Colors.ENDC}\n")


def print_success(text):
    """Print success message"""
    try:
        print(f"{Colors.GREEN}✓ {text}{Colors.ENDC}")
    except UnicodeEncodeError:
        print(f"{Colors.GREEN}[OK] {text}{Colors.ENDC}")


def print_error(text):
    """Print error message"""
    try:
        print(f"{Colors.RED}✗ {text}{Colors.ENDC}")
    except UnicodeEncodeError:
        print(f"{Colors.RED}[ERROR] {text}{Colors.ENDC}")


def print_info(text):
    """Print info message"""
    try:
        print(f"{Colors.CYAN}ℹ {text}{Colors.ENDC}")
    except UnicodeEncodeError:
        print(f"{Colors.CYAN}[INFO] {text}{Colors.ENDC}")


def get_github_token() -> Optional[str]:
    """Get GitHub token from environment variable or prompt user"""
    token = os.environ.get('GITHUB_TOKEN')
    
    if not token:
        print_info("GitHub token not found in environment variable GITHUB_TOKEN")
        print_info("You can:")
        print("  1. Set environment variable: set GITHUB_TOKEN=your_token")
        print("  2. Enter token when prompted")
        print()
        print("To create a GitHub Personal Access Token:")
        print("  1. Go to: https://github.com/settings/tokens")
        print("  2. Click 'Generate new token (classic)'")
        print("  3. Select scopes: 'repo' (for private repos) or 'public_repo' (for public only)")
        print("  4. Copy the token")
        print()
        
        token = input(f"{Colors.BOLD}Enter your GitHub token (or press Enter to skip): {Colors.ENDC}").strip()
        
        if not token:
            return None
    
    return token


def list_repos_with_pygithub(token: str) -> List[Dict]:
    """List repositories using PyGithub library"""
    try:
        g = Github(token)
        user = g.get_user()
        
        repos = []
        print_info("Fetching repositories from GitHub...")
        
        for repo in user.get_repos():
            repos.append({
                'name': repo.name,
                'full_name': repo.full_name,
                'description': repo.description or '(No description)',
                'url': repo.html_url,
                'private': repo.private,
                'language': repo.language or 'N/A',
                'stars': repo.stargazers_count,
                'forks': repo.forks_count,
                'updated': repo.updated_at.strftime('%Y-%m-%d %H:%M:%S') if repo.updated_at else 'N/A',
                'created': repo.created_at.strftime('%Y-%m-%d') if repo.created_at else 'N/A',
            })
        
        return repos
    except Exception as e:
        print_error(f"Error using PyGithub: {e}")
        return []


def list_repos_with_requests(token: str) -> List[Dict]:
    """List repositories using requests library (fallback)"""
    try:
        headers = {
            'Authorization': f'token {token}',
            'Accept': 'application/vnd.github.v3+json',
        }
        
        repos = []
        page = 1
        per_page = 100
        
        print_info("Fetching repositories from GitHub API...")
        
        while True:
            url = f'https://api.github.com/user/repos?page={page}&per_page={per_page}&sort=updated'
            response = requests.get(url, headers=headers)
            
            if response.status_code != 200:
                print_error(f"API Error: {response.status_code}")
                print_error(f"Response: {response.text}")
                break
            
            data = response.json()
            
            if not data:
                break
            
            for repo in data:
                repos.append({
                    'name': repo['name'],
                    'full_name': repo['full_name'],
                    'description': repo.get('description') or '(No description)',
                    'url': repo['html_url'],
                    'private': repo['private'],
                    'language': repo.get('language') or 'N/A',
                    'stars': repo.get('stargazers_count', 0),
                    'forks': repo.get('forks_count', 0),
                    'updated': repo.get('updated_at', '')[:19].replace('T', ' ') if repo.get('updated_at') else 'N/A',
                    'created': repo.get('created_at', '')[:10] if repo.get('created_at') else 'N/A',
                })
            
            # Check if there are more pages
            if len(data) < per_page:
                break
            
            page += 1
        
        return repos
    except Exception as e:
        print_error(f"Error using requests: {e}")
        return []


def display_repos(repos: List[Dict]):
    """Display repositories in a formatted table"""
    if not repos:
        print_error("No repositories found!")
        return
    
    print_header(f"Your GitHub Repositories ({len(repos)} total)")
    
    # Sort by updated date (most recent first)
    repos.sort(key=lambda x: x['updated'], reverse=True)
    
    # Print table header
    print(f"{Colors.BOLD}{'Name':<30} {'Visibility':<12} {'Language':<12} {'Stars':<8} {'Updated':<20}{Colors.ENDC}")
    print(f"{'-'*30} {'-'*12} {'-'*12} {'-'*8} {'-'*20}")
    
    for repo in repos:
        try:
            visibility = "🔒 Private" if repo['private'] else "🌐 Public"
        except UnicodeEncodeError:
            visibility = "[Private]" if repo['private'] else "[Public]"
        name = repo['name'][:28] + ".." if len(repo['name']) > 28 else repo['name']
        language = repo['language'][:10] if repo['language'] != 'N/A' else 'N/A'
        
        print(f"{name:<30} {visibility:<12} {language:<12} {repo['stars']:<8} {repo['updated']:<20}")
    
    print()
    
    # Show detailed info option
    print_info("Detailed repository information:")
    print()
    
    for i, repo in enumerate(repos[:10], 1):  # Show first 10 in detail
        print(f"{Colors.BOLD}{i}. {repo['full_name']}{Colors.ENDC}")
        print(f"   Description: {repo['description']}")
        print(f"   URL: {repo['url']}")
        print(f"   Visibility: {'Private' if repo['private'] else 'Public'}")
        print(f"   Language: {repo['language']}")
        print(f"   Stars: {repo['stars']} | Forks: {repo['forks']}")
        print(f"   Created: {repo['created']} | Updated: {repo['updated']}")
        print()
    
    if len(repos) > 10:
        print_info(f"... and {len(repos) - 10} more repositories")
        print()
    
    # Summary
    private_count = sum(1 for r in repos if r['private'])
    public_count = len(repos) - private_count
    
    print_header("Summary")
    print(f"Total repositories: {len(repos)}")
    print(f"Public: {public_count}")
    print(f"Private: {private_count}")
    print(f"Total stars: {sum(r['stars'] for r in repos)}")
    print(f"Total forks: {sum(r['forks'] for r in repos)}")


def main():
    """Main function"""
    print_header("GitHub Repository Lister")
    
    # Check dependencies
    if not USE_PYGITHUB and not USE_REQUESTS:
        print_error("Required libraries not found!")
        print()
        print("Please install one of the following:")
        print("  pip install PyGithub")
        print("  or")
        print("  pip install requests")
        sys.exit(1)
    
    # Get token
    token = get_github_token()
    if not token:
        print_error("GitHub token is required to access your repositories")
        sys.exit(1)
    
    # List repositories
    if USE_PYGITHUB:
        repos = list_repos_with_pygithub(token)
    else:
        repos = list_repos_with_requests(token)
    
    if repos:
        display_repos(repos)
        print_success("Done!")
    else:
        print_error("Failed to fetch repositories")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Interrupted by user{Colors.ENDC}")
        sys.exit(0)
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

