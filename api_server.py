# -*- coding: utf-8 -*-
"""
高校图书馆借阅预测推荐系统 - API 服务器 (FastAPI)
"""

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import torch
import pickle
import os
from collections import defaultdict
import re
import sys

# 导入项目模块
from model import DeepFM
from predict import predict_for_user, load_model_and_data, load_inference_data

# --- 全局变量 --- #
MODEL = None
ENCODERS = None
NORM_PARAMS = None
ITEMS_DF = None
INTERACTIONS_DF = None
USER_HISTORY = None
USER_PROFILES = None
USER_TYPES = None

# --- FastAPI 应用 --- #
app = FastAPI(
    title="智阅AI推荐系统API",
    description="为高校图书馆提供基于DeepFM的个性化图书推荐服务。",
    version="1.0.0",
)

class RecommendationResponse(BaseModel):
    user_id: int
    recommended_book_id: int
    book_title: str
    author: str
    reason: str

@app.on_event("startup")
async def startup_event():
    """在服务器启动时加载所有模型和数据"""
    global MODEL, ENCODERS, NORM_PARAMS, ITEMS_DF, INTERACTIONS_DF, USER_HISTORY, USER_PROFILES, USER_TYPES
    
    print("🚀 服务器启动中，正在加载模型和数据...")
    
    try:
        MODEL, ENCODERS, NORM_PARAMS, ITEMS_DF, INTERACTIONS_DF = \
            load_model_and_data(use_multitask=False) # 强制使用标准DeepFM

        _, _, USER_HISTORY = load_inference_data()

        # 尝试加载用户画像
        try:
            with open('processed_data/user_profiles.pkl', 'rb') as f:
                profile_data = pickle.load(f)
                USER_PROFILES = profile_data['profiles']
                USER_TYPES = profile_data['types']
            print("✅ 用户画像加载成功")
        except FileNotFoundError:
            print("⚠️  未找到用户画像文件，推荐可能不包含用户画像特征")

        print("✅ 模型和数据加载完成，服务器准备就绪！")
        
    except Exception as e:
        print(f"🔴 服务器启动失败: {e}")
        # 在这种情况下，服务器将无法正常工作，但仍会启动
        # 可以在请求时检查模型是否加载

@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
async def get_recommendation(user_id: int):
    """为指定用户生成图书推荐"""
    if not all([MODEL, ENCODERS, NORM_PARAMS, ITEMS_DF, INTERACTIONS_DF, USER_HISTORY]):
        raise HTTPException(status_code=503, detail="服务尚未准备好，模型或数据未加载")

    if user_id not in USER_HISTORY:
        raise HTTPException(status_code=404, detail=f"用户ID {user_id} 不存在或没有借阅历史")

    try:
        decision_log = {}
        user_profile = USER_PROFILES.get(user_id) if USER_PROFILES else None
        user_type = USER_TYPES.get(user_id) if USER_TYPES else None

        recommended_book_id = predict_for_user(
            user_id,
            MODEL,
            ENCODERS,
            NORM_PARAMS,
            USER_HISTORY,
            ITEMS_DF,
            INTERACTIONS_DF,
            decision_log=decision_log,
            user_profile=user_profile,
            user_type=user_type
        )

        book_info = ITEMS_DF[ITEMS_DF['book_id'] == recommended_book_id].iloc[0]
        reason = decision_log.get(user_id, "智能推荐")

        return {
            "user_id": user_id,
            "recommended_book_id": recommended_book_id,
            "book_title": book_info['题名'],
            "author": book_info['作者'],
            "reason": reason
        }

    except Exception as e:
        print(f"🔴 为用户 {user_id} 生成推荐时出错: {e}")
        raise HTTPException(status_code=500, detail="生成推荐时发生内部错误")

@app.get("/")
async def root():
    return {"message": "欢迎使用智阅AI推荐系统API"}

if __name__ == "__main__":
    print("启动API服务器，请访问 http://127.0.0.1:8001")
    uvicorn.run(app, host="127.0.0.1", port=8001)
