"""Custom Streamlit v2 calendar widget highlighting dates with trade history in green."""

from __future__ import annotations

from typing import Any, List

import streamlit as st
from streamlit.errors import StreamlitAPIException

_CALENDAR_HTML = """\
<div class="cal-card">
  <div class="cal-header">
    <button type="button" class="nav-btn" id="prevBtn" aria-label="Previous month">&#9664;</button>
    <div class="month-title" id="monthTitle"></div>
    <div class="header-actions">
      <button type="button" class="today-btn" id="todayBtn">Today</button>
      <button type="button" class="nav-btn" id="nextBtn" aria-label="Next month">&#9654;</button>
    </div>
  </div>
  <div class="dow-row">
    <div>Sun</div><div>Mon</div><div>Tue</div><div>Wed</div><div>Thu</div><div>Fri</div><div>Sat</div>
  </div>
  <div class="days-grid" id="daysGrid"></div>
  <div class="cal-legend">
    <span class="legend-item"><span class="dot-green"></span> History available (<span id="modeBadge"></span>)</span>
    <span class="legend-item"><span class="dot-sel"></span> Selected</span>
  </div>
</div>
"""

_CALENDAR_CSS = """\
.cal-card {
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  background: var(--st-background-color, #ffffff);
  color: var(--st-text-color, #0f172a);
  border: 1px solid rgba(15, 23, 42, 0.12);
  border-radius: 10px;
  padding: 12px;
  box-sizing: border-box;
  width: 100%;
}
.cal-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}
.month-title {
  font-weight: 700;
  font-size: 14px;
  text-align: center;
  flex: 1;
}
.header-actions {
  display: flex;
  align-items: center;
  gap: 4px;
}
.nav-btn, .today-btn {
  border: 1px solid rgba(15, 23, 42, 0.16);
  background: transparent;
  color: inherit;
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
  cursor: pointer;
}
.nav-btn:hover, .today-btn:hover {
  background: rgba(15, 23, 42, 0.06);
}
.dow-row, .days-grid {
  display: grid;
  grid-template-columns: repeat(7, 1fr);
  gap: 4px;
  text-align: center;
}
.dow-row {
  font-size: 11px;
  font-weight: 600;
  opacity: 0.65;
  margin-bottom: 6px;
}
.day-btn {
  border: 1px solid transparent;
  background: transparent;
  color: inherit;
  border-radius: 7px;
  height: 32px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
}
.day-btn:hover {
  background: rgba(15, 23, 42, 0.08);
}
.day-btn.has-history {
  background: #16a34a;
  color: #ffffff;
  font-weight: 700;
}
.day-btn.has-history:hover {
  background: #15803d;
}
.day-btn.is-selected {
  outline: 2px solid #0f172a;
  outline-offset: 1px;
  font-weight: 700;
}
.day-btn.is-selected:not(.has-history) {
  background: rgba(15, 23, 42, 0.10);
}
.day-btn.is-today:not(.is-selected):not(.has-history) {
  border-color: rgba(15, 23, 42, 0.35);
}
.day-empty {
  height: 32px;
}
.cal-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px solid rgba(15, 23, 42, 0.08);
  font-size: 11px;
  opacity: 0.85;
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.dot-green {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  background: #16a34a;
  display: inline-block;
}
.dot-sel {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  border: 2px solid #0f172a;
  display: inline-block;
  box-sizing: border-box;
}
"""

_CALENDAR_JS = """\
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  if (!parentElement) return;

  const selectedDate = (data && data.selected_date) || "";
  const todayDate = (data && data.today_date) || selectedDate;
  const mode = (data && data.mode) || "PAPER";
  const activeSet = new Set((data && data.active_dates) || []);

  if (!parentElement._viewState) {
    const parts = (selectedDate || todayDate).split("-");
    const y = parseInt(parts[0], 10) || new Date().getFullYear();
    const m = (parseInt(parts[1], 10) || (new Date().getMonth() + 1)) - 1;
    parentElement._viewState = { year: y, month: m };
  }

  const monthNames = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
  ];

  const pad = (n) => String(n).padStart(2, "0");

  const render = () => {
    const { year, month } = parentElement._viewState;
    const titleEl = parentElement.querySelector("#monthTitle");
    const gridEl = parentElement.querySelector("#daysGrid");
    const modeEl = parentElement.querySelector("#modeBadge");
    if (!titleEl || !gridEl) return;

    titleEl.textContent = `${monthNames[month]} ${year}`;
    if (modeEl) modeEl.textContent = mode;

    gridEl.innerHTML = "";
    const firstDow = new Date(year, month, 1).getDay();
    const daysInMonth = new Date(year, month + 1, 0).getDate();

    for (let i = 0; i < firstDow; i++) {
      const blank = document.createElement("div");
      blank.className = "day-empty";
      gridEl.appendChild(blank);
    }

    for (let d = 1; d <= daysInMonth; d++) {
      const iso = `${year}-${pad(month + 1)}-${pad(d)}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "day-btn";
      btn.textContent = String(d);
      if (activeSet.has(iso)) btn.classList.add("has-history");
      if (iso === selectedDate) btn.classList.add("is-selected");
      if (iso === todayDate) btn.classList.add("is-today");
      btn.title = activeSet.has(iso) ? `${iso}: Trade history available` : iso;
      btn.onclick = () => {
        setStateValue("selected_date", iso);
      };
      gridEl.appendChild(btn);
    }
  };

  const prevBtn = parentElement.querySelector("#prevBtn");
  const nextBtn = parentElement.querySelector("#nextBtn");
  const todayBtn = parentElement.querySelector("#todayBtn");

  if (prevBtn) {
    prevBtn.onclick = () => {
      let { year, month } = parentElement._viewState;
      month -= 1;
      if (month < 0) { month = 11; year -= 1; }
      parentElement._viewState = { year, month };
      render();
    };
  }
  if (nextBtn) {
    nextBtn.onclick = () => {
      let { year, month } = parentElement._viewState;
      month += 1;
      if (month > 11) { month = 0; year += 1; }
      parentElement._viewState = { year, month };
      render();
    };
  }
  if (todayBtn) {
    todayBtn.onclick = () => {
      const parts = todayDate.split("-");
      if (parts.length === 3) {
        parentElement._viewState = {
          year: parseInt(parts[0], 10),
          month: parseInt(parts[1], 10) - 1,
        };
      }
      setStateValue("selected_date", todayDate);
      render();
    };
  }

  render();
}
"""

@st.cache_resource
def _get_calendar_component() -> Any:
    """Register the CCv2 calendar once per Streamlit Runtime instance."""
    return st.components.v2.component(
        "trade_history_calendar",
        html=_CALENDAR_HTML,
        css=_CALENDAR_CSS,
        js=_CALENDAR_JS,
    )


def trade_history_calendar(
    *,
    selected_date: str,
    today_date: str,
    active_dates: List[str],
    mode: str,
    key: str = "history_calendar",
) -> str:
    """Render an interactive calendar with green highlights for dates that have trades."""
    comp_state = st.session_state.get(key, {})
    current_selected = comp_state.get("selected_date") or selected_date
    payload = {
        "selected_date": current_selected,
        "today_date": today_date,
        "active_dates": sorted(set(active_dates)),
        "mode": mode,
    }
    try:
        comp = _get_calendar_component()
        result = comp(
            key=key,
            data=payload,
            on_selected_date_change=lambda: None,
        )
    except StreamlitAPIException:
        _get_calendar_component.clear()
        comp = _get_calendar_component()
        result = comp(
            key=key,
            data=payload,
            on_selected_date_change=lambda: None,
        )
    return getattr(result, "selected_date", None) or current_selected
