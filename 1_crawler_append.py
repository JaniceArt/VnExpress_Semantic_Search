import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import os

def crawl_vnexpress_category(category_url, category_name, num_pages=20):
    """
    Crawl articles with improved headers to bypass detection.
    """
    data = []
    print(f"Processing category: {category_name}...")
    
    # Random User-Agents to rotate
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0'
    ]
    
    for page in range(1, num_pages + 1):
        if page == 1:
            url = category_url
        else:
            url = f"{category_url}-p{page}"
            
        try:
            # Pick a random user agent for each request
            headers = {
                'User-Agent': random.choice(user_agents),
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
                'Referer': 'https://vnexpress.net/',
            }
            
            response = requests.get(url, headers=headers, timeout=15)
            
            if response.status_code != 200:
                print(f"   [!] Failed Page {page} (Status: {response.status_code})")
                continue

            soup = BeautifulSoup(response.text, 'html.parser')
            articles = soup.find_all('article', class_='item-news')
            
            # Retry logic if blocked
            if len(articles) == 0:
                # Try finding titles directly (structure variation)
                titles = soup.find_all('h3', class_='title-news')
                if not titles:
                    print(f"   [!] Page {page} blocked/empty. Waiting 5s...")
                    time.sleep(5)
                    continue
                articles = [t.parent for t in titles]

            count = 0
            for art in articles:
                title_tag = art.find('h3', class_='title-news')
                desc_tag = art.find('p', class_='description')
                
                # Flexible search for title
                if not title_tag: title_tag = art.find('a', title=True)

                if title_tag and desc_tag:
                    link_tag = title_tag.find('a')
                    if not link_tag and title_tag.name == 'a': link_tag = title_tag
                    
                    if link_tag:
                        link = link_tag['href']
                        title = title_tag.text.strip()
                        desc = desc_tag.text.strip()
                        
                        if "video" not in link and len(desc) > 30:
                            data.append({
                                "query": title,
                                "document": desc,
                                "category": category_name,
                                "url": link
                            })
                            count += 1
            
            print(f"   + {category_name} (Page {page}): Found {count} new articles.")
            time.sleep(random.uniform(2.0, 4.0))
            
        except Exception as e:
            print(f"   [!] Error: {e}")
            
    return data

if __name__ == "__main__":
    # FILE PATH
    existing_file = "vnexpress_raw.csv"
    
    # 1. Load existing data
    if os.path.exists(existing_file):
        print(f"Reading existing file: {existing_file}...")
        df_old = pd.read_csv(existing_file)
        print(f"Current total articles: {len(df_old)}")
    else:
        print("No existing file found. Creating new...")
        df_old = pd.DataFrame(columns=['query', 'document', 'category', 'url'])

    # 2. Define NEW specific sub-categories (Easier to crawl)
    # Using sub-categories avoids the main page blocks
    more_categories = [
        ("https://vnexpress.net/the-gioi/quan-su", "Military"),
        ("https://vnexpress.net/phap-luat/ho-so-pha-an", "Criminal Files"),
        ("https://vnexpress.net/kinh-doanh/bat-dong-san", "Real Estate"),
        ("https://vnexpress.net/so-hoa/cong-nghe", "Tech"),
        ("https://vnexpress.net/suc-khoe/dinh-duong", "Nutrition"),
        ("https://vnexpress.net/du-lich/diem-den", "Destinations"),
        ("https://vnexpress.net/oto-xe-may", "Car & Bike"),
        ("https://vnexpress.net/tam-su", "Confessions"),
        ("https://vnexpress.net/giai-tri/gioi-sao", "Celebrities"),
        ("https://vnexpress.net/the-thao/bong-da", "Football")
    ]
    
    new_articles = []
    
    # 3. Crawl more
    for url, name in more_categories:
        # Crawl 10 pages per sub-category
        data = crawl_vnexpress_category(url, name, num_pages=10)
        new_articles.extend(data)
        print(f"Done {name}. Buffer: {len(new_articles)} new items.\n")

    # 4. Merge and Save
    if new_articles:
        df_new = pd.DataFrame(new_articles)
        
        # Combine old and new
        df_final = pd.concat([df_old, df_new], ignore_index=True)
        
        # Remove duplicates based on Title and Content
        before_dedup = len(df_final)
        df_final.drop_duplicates(subset=['query'], inplace=True)
        df_final.drop_duplicates(subset=['document'], inplace=True)
        
        # Save
        df_final.to_csv(existing_file, index=False, encoding='utf-8')
        
        print("="*40)
        print("UPDATE COMPLETE")
        print(f"Old count: {len(df_old)}")
        print(f"New articles found: {len(df_new)}")
        print(f"Total after merging & cleaning: {len(df_final)}")
        print(f"Saved to: {existing_file}")
        print("="*40)
    else:
        print("No new articles found. Try again later or check connection.")