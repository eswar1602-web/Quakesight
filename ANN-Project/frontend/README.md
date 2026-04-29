# Earthquake Building Damage Detection Frontend

React + Vite frontend for a Flask backend running at `http://localhost:5000`.

## Prerequisites

- Node.js 18+ (includes npm)
- Flask backend running on `http://localhost:5000`

## Run

```bash
npm install
npm run dev
```

Open the printed local URL (usually `http://localhost:5173`).

## Build

```bash
npm run build
npm run preview
```

## Backend API expected

- `GET /health`
- `POST /predict` with `FormData` key `file`
