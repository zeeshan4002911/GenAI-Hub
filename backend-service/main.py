import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

# Module imports
from agents import base

app = FastAPI()


@app.get("/")
def read_root():
    return {"message": "Welcome to FastAPI"}


@app.get("/sample-agent")
def sample_agent():
    res = base.sample_graph()
    return res
