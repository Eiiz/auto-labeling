"""
Simple GitHub Repository Lister using requests
Checks for various authentication methods
"""

import os
import sys
import requests

# Fix Windows encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def get_token():
    """Try to find GitHub token from various sources"""
    # Check environment variables
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        return token
    
    # Check other common env var names
    for var in ['GITHUB_ACCESS_TOKEN', 'GH_TOKEN', 'GITHUB_API_TOKEN']:
        token = os.environ.get(var)
        if token:
            return token
    
    return None

def list_repos():
    """List repositories using GitHub API"""
    token = get_token()
    
    headers = {
        'Accept': 'application/vnd.github.v3+json',
    }
    
    if token:
        headers['Authorization'] = f'token {token}'
        print("[INFO] Using token authentication")
    else:
        print("[INFO] Trying unauthenticated access (public repos only)")
    
    repos = []
    page = 1
    
    # Try to get username first
    username = None
    if token:
        try:
            response = requests.get('https://api.github.com/user', headers=headers)
            if response.status_code == 200:
                user_data = response.json()
                username = user_data.get('login')
                print(f"[INFO] Authenticated as: {username}")
        except:
            pass
    
    # If no username, we can't list user repos without auth
    if not username and not token:
        print("[ERROR] No authentication found. Cannot list your repositories.")
        print("\nTo authenticate:")
        print("1. Go to: https://github.com/settings/tokens")
        print("2. Generate a new token with 'repo' scope")
        print("3. Set environment variable: set GITHUB_TOKEN=your_token")
        return []
    
    # List repos
    print("[INFO] Fetching repositories...")
    while True:
        if username:
            url = f'https://api.github.com/users/{username}/repos?page={page}&per_page=100&sort=updated'
        else:
            url = f'https://api.github.com/user/repos?page={page}&per_page=100&sort=updated'
        
        try:
            response = requests.get(url, headers=headers)
            
            if response.status_code == 401:
                print("[ERROR] Authentication failed")
                return []
            elif response.status_code == 403:
                print("[ERROR] Rate limit exceeded or insufficient permissions")
                return []
            elif response.status_code != 200:
                print(f"[ERROR] API Error: {response.status_code}")
                break
            
            data = response.json()
            if not data:
                break
            
            for repo in data:
                repos.append({
                    'name': repo['name'],
                    'full_name': repo['full_name'],
                    'url': repo['html_url'],
                    'private': repo['private'],
                    'language': repo.get('language') or 'N/A',
                    'stars': repo.get('stargazers_count', 0),
                    'updated': repo.get('updated_at', '')[:10] if repo.get('updated_at') else 'N/A',
                })
            
            if len(data) < 100:
                break
            
            page += 1
        except Exception as e:
            print(f"[ERROR] {e}")
            break
    
    return repos

def main():
    print("\n" + "="*70)
    print("GitHub Repository Lister".center(70))
    print("="*70 + "\n")
    
    repos = list_repos()
    
    if not repos:
        return
    
    print(f"\n[SUCCESS] Found {len(repos)} repositories\n")
    print(f"{'Name':<40} {'Visibility':<12} {'Stars':<8} {'Updated':<12}")
    print("-" * 72)
    
    for repo in repos[:20]:  # Show first 20
        vis = "Private" if repo['private'] else "Public"
        name = repo['name'][:38]
        print(f"{name:<40} {vis:<12} {repo['stars']:<8} {repo['updated']:<12}")
    
    if len(repos) > 20:
        print(f"\n... and {len(repos) - 20} more repositories")
    
    print(f"\nTotal: {len(repos)} repositories")

if __name__ == "__main__":
    main()

