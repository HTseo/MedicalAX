from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import config
from routers import health, dataset, models, inference, text2sql, pipeline, data_upload, rag, training, ensemble, report

app = FastAPI(title="COVID-19 Audio ML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[config.FRONTEND_ORIGIN],
    allow_origin_regex=r"http://localhost:\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/results", StaticFiles(directory=config.RESULTS_DIR), name="results")

app.include_router(health.router)
app.include_router(dataset.router)
app.include_router(models.router)
app.include_router(inference.router)
app.include_router(text2sql.router)
app.include_router(pipeline.router)
app.include_router(data_upload.router)
app.include_router(rag.router)
app.include_router(training.router)
app.include_router(ensemble.router)
app.include_router(report.router)
