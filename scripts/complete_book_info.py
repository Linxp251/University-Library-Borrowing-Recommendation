"""
图书信息补全脚本
通过豆瓣API完善图书信息
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import time
from database.db_manager import get_db_manager

# 豆瓣API
DOUBAN_API = "https://api.douban.com/v2/book/isbn/{isbn}"

def fetch_book_info(isbn):
    """通过ISBN从豆瓣获取图书信息"""
    url = DOUBAN_API.format(isbn=isbn)
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()
    return None

def update_book(book_id, data):
    """更新图书信息"""
    # 实现数据库更新逻辑
    pass

def main():
    db_manager = get_db_manager()
    # 获取所有信息不全的图书
    incomplete_books = db_manager.get_incomplete_books()
    
    for book in incomplete_books:
        info = fetch_book_info(book.isbn)
        if info:
            update_book(book.id, {
                'title': info.get('title', book.title),
                'author': ', '.join(info.get('author', [book.author])),
                'publisher': info.get('publisher', book.publisher),
                'summary': info.get('summary', book.summary),
                'cover_url': info.get('images', {}).get('large', book.cover_url),
                'publish_year': info.get('pubdate', book.publish_year),
                'isbn': info.get('isbn13', book.isbn)
            })
        time.sleep(1)  # 避免频繁请求

if __name__ == "__main__":
    main()
