import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random

def crawl_vnexpress_category(category_url, category_name, num_pages=20):
    """
    Crawl articles from a specific category on VnExpress with anti-bot protection.
    """
    data = []
    print(f"Processing category: {category_name}...")
    
    # Headers to mimic a real Chrome browser
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
        'Referer': 'https://vnexpress.net/',
        'Accept-Language': 'vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7'
    }
    
    for page in range(1, num_pages + 1):
        # Construct URL (Page 1 is base URL, others append -pX)
        if page == 1:
            url = category_url
        else:
            url = f"{category_url}-p{page}"
            
        try:
            response = requests.get(url, headers=headers, timeout=15)
            
            if response.status_code != 200:
                print(f"   [!] Failed Page {page} (Status: {response.status_code})")
                continue

            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Strategy 1: Find by article tag (Standard)
            articles = soup.find_all('article', class_='item-news')
            
            # Strategy 2: If empty, find by title tag (Fallback)
            if len(articles) == 0:
                titles = soup.find_all('h3', class_='title-news')
                articles = [t.parent for t in titles]

            # Strategy 3: Retry mechanism if blocked (0 articles found)
            if len(articles) == 0:
                print(f"   [!] Page {page} returned 0 articles. Waiting 10s to retry...")
                time.sleep(10)
                # Update headers to avoid cache and try again
                headers['Cache-Control'] = 'no-cache'
                response = requests.get(url, headers=headers, timeout=15)
                soup = BeautifulSoup(response.text, 'html.parser')
                articles = soup.find_all('article', class_='item-news')

            count_per_page = 0
            for art in articles:
                title_tag = art.find('h3', class_='title-news')
                desc_tag = art.find('p', class_='description')
                
                # Check for alternative HTML structure
                if not title_tag:
                    title_tag = art.find('a', title=True)
                
                if title_tag and desc_tag:
                    link_tag = title_tag.find('a')
                    # Handle cases where title_tag is the link itself
                    if not link_tag and title_tag.name == 'a':
                        link_tag = title_tag
                    
                    if link_tag:
                        link = link_tag['href']
                        title = title_tag.text.strip()
                        desc = desc_tag.text.strip()
                        
                        # Filter out videos, podcasts, and short descriptions
                        if "video" not in link and "podcast" not in link and len(desc) > 30:
                            data.append({
                                "query": title,
                                "document": desc,
                                "category": category_name,
                                "url": link
                            })
                            count_per_page += 1
            
            print(f"   Category: {category_name} - Page {page}: Collected {count_per_page} articles.")
            
            # Random sleep between 3 to 6 seconds to act like a human
            time.sleep(random.uniform(3.0, 6.0))
            
        except Exception as e:
            print(f"   [!] Error on page {page}: {e}")
            
    return data

if __name__ == "__main__":
    # Expanded list of 12 categories
    categories = [
        ("https://vnexpress.net/the-gioi", "World"),
        ("https://vnexpress.net/thoi-su", "News"),
        ("https://vnexpress.net/kinh-doanh", "Business"),
        ("https://vnexpress.net/khoa-hoc", "Science"),
        ("https://vnexpress.net/giai-tri", "Entertainment"),
        ("https://vnexpress.net/the-thao", "Sports"),
        ("https://vnexpress.net/phap-luat", "Law"),
        ("https://vnexpress.net/giao-duc", "Education"),
        ("https://vnexpress.net/suc-khoe", "Health"),
        ("https://vnexpress.net/doi-song", "Life"),
        ("https://vnexpress.net/du-lich", "Travel"),
        ("https://vnexpress.net/so-hoa", "Digital")
    ]
    
    all_articles = []
    
    # Crawl each category (20 pages each -> approx 5000-6000 total articles)
    for url, name in categories:
        cat_data = crawl_vnexpress_category(url, name, num_pages=20)
        all_articles.extend(cat_data)
        print(f"Finished {name}. Total collected: {len(all_articles)}\n")
    
    # Create DataFrame
    df = pd.DataFrame(all_articles)
    
    # Remove duplicates
    if not df.empty:
        df.drop_duplicates(subset=['query'], inplace=True)
        df.to_csv("vnexpress_raw.csv", index=False, encoding='utf-8')
        print("CRAWLING COMPLETE")
        print(f"Total articles saved: {len(df)}")
    else:
        print("No articles found. Please check your connection.")