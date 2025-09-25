from fastapi import FastAPI

import utility        # make sure your file is named utility.py
import posture_api

app = FastAPI()

# Include routers
app.include_router(posture_api.router)

@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}

@app.get("/")
async def root():
    return {"message": "Hello, FastAPI!"}
