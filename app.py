import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="주말 영화 예매 실패 방지 예측기", page_icon="🎬", layout="wide")

API_KEY = "560a557926752cca1b3021ec378174b4"

REGION_CODES = {
    "전남광주통합특별시 (광주+전남)": ["0105050", "0105130"],
    "광주광역시": ["0105050"],
    "전라남도": ["0105130"],
    "서울특별시": ["0105000"],
    "경기도": ["0105010"],
    "부산광역시": ["0105020"],
    "대구광역시": ["0105030"],
    "인천광역시": ["0105040"],
    "대전광역시": ["0105060"],
    "울산광역시": ["0105070"],
    "세종특별자치시": ["0105080"],
    "강원특별자치도": ["0105090"],
    "충청북도": ["0105100"],
    "충청남도": ["0105110"],
    "전북특별자치도": ["0105120"],
    "경상북도": ["0105140"],
    "경상남도": ["0105150"],
    "제주특별자치도": ["0105160"],
    "전국 전체": [
        "0105000", "0105010", "0105020", "0105030", "0105040", "0105050",
        "0105060", "0105070", "0105080", "0105090", "0105100", "0105110",
        "0105120", "0105130", "0105140", "0105150", "0105160"
    ]
}

def detect_brand(name: str) -> str:
    upper_name = str(name).upper()
    if "CGV" in upper_name:
        return "CGV"
    if "메가박스" in str(name) or "MEGABOX" in upper_name:
        return "메가박스"
    if "롯데시네마" in str(name) or "LOTTE" in upper_name:
        return "롯데시네마"
    return "기타 상영관"

@st.cache_data(ttl=3600)
def fetch_kobis_data(api_key, area_codes, days=21):
    data_list = []
    last_error = None

    for i in range(1, days + 1):
        target_date = datetime.now() - timedelta(days=i)
        date_str = target_date.strftime("%Y%m%d")
        weekday = target_date.weekday()
        is_sat = 1 if weekday == 5 else 0
        is_sun = 1 if weekday == 6 else 0

        day_items = []
        for code in area_codes:
            url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/boxoffice/"
                f"searchDailyBoxOfficeList.json?key={api_key}&targetDt={date_str}"
            )
            if code:
                url += f"&wideAreaCd={code}"
            try:
                res = requests.get(url, timeout=8)
                if res.status_code == 200:
                    payload = res.json()
                    if "faultInfo" in payload:
                        last_error = payload["faultInfo"].get("message", str(payload["faultInfo"]))
                        continue
                    box_list = payload.get("boxOfficeResult", {}).get("dailyBoxOfficeList", [])
                    for item in box_list:
                        day_items.append({
                            "date": date_str,
                            "movie_name": item.get("movieNm"),
                            "screen_count": int(item.get("scrnCnt", 0)),
                            "show_count": int(item.get("showCnt", 0)),
                            "is_saturday": is_sat,
                            "is_sunday": is_sun,
                            "audience_count": int(item.get("audiCnt", 0))
                        })
                else:
                    last_error = f"HTTP {res.status_code}"
            except Exception as e:
                last_error = str(e)
                continue

        if not day_items:
            fallback_url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/boxoffice/"
                f"searchDailyBoxOfficeList.json?key={api_key}&targetDt={date_str}"
            )
            try:
                res = requests.get(fallback_url, timeout=8)
                if res.status_code == 200:
                    payload = res.json()
                    if "faultInfo" in payload:
                        last_error = payload["faultInfo"].get("message", str(payload["faultInfo"]))
                    else:
                        box_list = payload.get("boxOfficeResult", {}).get("dailyBoxOfficeList", [])
                        for item in box_list:
                            day_items.append({
                                "date": date_str,
                                "movie_name": item.get("movieNm"),
                                "screen_count": int(item.get("scrnCnt", 0)),
                                "show_count": int(item.get("showCnt", 0)),
                                "is_saturday": is_sat,
                                "is_sunday": is_sun,
                                "audience_count": int(item.get("audiCnt", 0))
                            })
            except Exception as e:
                last_error = str(e)

        data_list.extend(day_items)

    df_raw = pd.DataFrame(data_list)
    if df_raw.empty:
        return df_raw, last_error

    return df_raw.groupby(["date", "movie_name", "is_saturday", "is_sunday"], as_index=False).agg({
        "screen_count": "sum",
        "show_count": "sum",
        "audience_count": "sum"
    }), None

@st.cache_data(ttl=86400)
def fetch_kobis_all_theaters(api_key, area_codes):
    theaters = []
    for code in area_codes:
        page = 1
        while True:
            url = (
                f"https://kobis.or.kr/kobisopenapi/webservice/rest/theater/"
                f"searchTheaterList.json?key={api_key}&wideAreaCd={code}&curPage={page}&itemPerPage=100"
            )
            try:
                res = requests.get(url, timeout=8)
                if res.status_code != 200:
                    break
                result = res.json().get("theaterListResult", {})
                tot_cnt = int(result.get("totCnt", 0))
                t_list = result.get("theaterList", [])
                if not t_list:
                    break
                for t in t_list:
                    name = t.get("theaterNm")
                    if name:
                        theaters.append({
                            "theater_name": name,
                            "region_code": code,
                            "brand": detect_brand(name)
                        })
                if page * 100 >= tot_cnt:
                    break
                page += 1
            except Exception:
                break

    if not theaters:
        return pd.DataFrame(columns=["theater_name", "region_code", "brand", "capacity_weight"])

    df_t = pd.DataFrame(theaters).drop_duplicates(subset=["theater_name"]).reset_index(drop=True)
    total = len(df_t)
    df_t["capacity_weight"] = [
        round(1.25 - (idx / max(1, total - 1)) * 0.35, 2) for idx in range(total)
    ]
    return df_t

def train_model(df):
    X = df[["screen_count", "show_count", "is_saturday", "is_sunday"]]
    y = df["audience_count"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False))
            ]), ["screen_count", "show_count"]),
            ("pass", "passthrough", ["is_saturday", "is_sunday"])
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("ridge", Ridge(alpha=1.0))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    model.fit(X, y)
    return model, r2, mae

st.title("🎬 주말·주중 영화 예매 실패 방지 & 극장별 혼잡도 예측 서비스")
st.markdown("KOBIS 공식 오픈 API와 `Ridge` 회귀 모델에 **주말·주중 특전 옵션**을 결합하여 좌석 매진 및 특전 소진 위험도를 예측합니다.")

with st.sidebar:
    st.header("🔍 예매 조건 설정")
    selected_region = st.selectbox("1. 권역 선택", list(REGION_CODES.keys()))
    area_codes = REGION_CODES[selected_region]

    if "custom_theaters" not in st.session_state:
        st.session_state.custom_theaters = []

    df_theaters = fetch_kobis_all_theaters(API_KEY, area_codes).copy()
    if st.session_state.custom_theaters:
        df_custom = pd.DataFrame(st.session_state.custom_theaters)
        df_theaters = pd.concat([df_custom, df_theaters], ignore_index=True).drop_duplicates(subset=["theater_name"]).reset_index(drop=True)

    if df_theaters.empty:
        df_theaters = pd.DataFrame([{
            "theater_name": f"{selected_region.split(' ')[0]} 대표 상영관",
            "region_code": area_codes[0],
            "brand": "기타 상영관",
            "capacity_weight": 1.0
        }])

    brand_options = ["전체", "CGV", "메가박스", "롯데시네마", "기타 상영관"]
    selected_brand = st.selectbox("1-1. 영화관 브랜드 선택", brand_options)

    if selected_brand != "전체":
        filtered_theaters = df_theaters[df_theaters["brand"] == selected_brand].reset_index(drop=True)
    else:
        filtered_theaters = df_theaters

    if filtered_theaters.empty:
        filtered_theaters = pd.DataFrame([{
            "theater_name": f"{selected_brand} ({selected_region.split(' ')[0]})",
            "region_code": area_codes[0],
            "brand": selected_brand,
            "capacity_weight": 1.0
        }])

    theater_names = filtered_theaters["theater_name"].tolist()
    selected_theater = st.selectbox("2. 방문 예정 영화관 선택", theater_names)

    with st.expander("➕ 목록에 없는 영화관 직접 추가"):
        custom_name = st.text_input("영화관 이름 입력 (예: CGV 전대)")
        if st.button("목록에 추가") and custom_name.strip():
            clean_name = custom_name.strip()
            st.session_state.custom_theaters.append({
                "theater_name": clean_name,
                "region_code": area_codes[0],
                "brand": detect_brand(clean_name),
                "capacity_weight": 1.15
            })
            st.rerun()

    today = datetime.now().date()
    days_ahead = (5 - today.weekday()) % 7
    default_sat = today + timedelta(days=days_ahead)
    target_date = st.date_input("3. 관람 희망 날짜", value=default_sat)

    st.divider()
    st.subheader("🎁 특전(굿즈) 옵션")
    goods_schedule = st.radio(
        "특전 지급 시기 선택",
        [
            "없음 (일반 관람)",
            "주말 특전 (토·일 한정)",
            "주중 특전 (월~금 한정)",
            "주중 + 주말 상시 특전"
        ],
        index=1
    )
    has_goods = goods_schedule != "없음 (일반 관람)"
    goods_type = st.selectbox(
        "특전 종류 (선택)",
        ["오리지널 티켓 / 필름마크 (인기 높음)", "A3 포스터 / 엽서 세트", "기타 일반 굿즈"],
        disabled=not has_goods
    )

with st.spinner(f"[{selected_region}] KOBIS 공식 API 데이터를 수집하고 모델을 학습 중입니다..."):
    df, api_err = fetch_kobis_data(API_KEY, area_codes, days=21)

if df.empty:
    st.error("데이터를 불러오지 못했습니다. KOBIS API 키가 올바르게 입력되었는지 확인해주세요.")
    if api_err:
        st.warning(f"상세 응답/오류: {api_err}")
else:
    model, r2, mae = train_model(df)

    recent_movies = df.sort_values(by=["date", "audience_count"], ascending=[False, False])["movie_name"].unique()
    selected_movie = st.selectbox("4. 관람할 영화를 선택하세요", recent_movies)

    weekday = target_date.weekday()
    is_weekend_day = weekday in [5, 6]
    is_sat = 1 if weekday == 5 else 0
    is_sun = 1 if weekday == 6 else 0

    movie_df = df[df["movie_name"] == selected_movie].sort_values(by="date", ascending=False)
    latest_row = movie_df.iloc[0]

    input_df = pd.DataFrame([{
        "screen_count": latest_row["screen_count"],
        "show_count": latest_row["show_count"],
        "is_saturday": is_sat,
        "is_sunday": is_sun
    }])

    pred_region_audience = max(0, int(round(model.predict(input_df)[0])))

    theater_row = filtered_theaters[filtered_theaters["theater_name"] == selected_theater].iloc[0]
    theater_weight = float(theater_row["capacity_weight"])
    num_theaters = max(1, len(df_theaters))

    show_cnt = max(1, latest_row["show_count"])
    estimated_theater_audience = int(round((pred_region_audience / num_theaters) * theater_weight))
    per_show_load = (pred_region_audience / show_cnt) * theater_weight
    base_score = int((per_show_load / 140) * 100)

    goods_bonus = 0
    goods_matched = False
    mismatch_msg = None

    if has_goods:
        if "오리지널 티켓" in goods_type:
            raw_bonus = 20
        elif "포스터" in goods_type:
            raw_bonus = 15
        else:
            raw_bonus = 10

        if goods_schedule == "주말 특전 (토·일 한정)":
            if is_weekend_day:
                goods_matched = True
                goods_bonus = raw_bonus
            else:
                mismatch_msg = "ℹ️ 선택하신 날짜는 **주중(평일)**이므로, **주말 특전**은 지급되지 않을 가능성이 높습니다."
        elif goods_schedule == "주중 특전 (월~금 한정)":
            if not is_weekend_day:
                goods_matched = True
                goods_bonus = raw_bonus
            else:
                mismatch_msg = "ℹ️ 선택하신 날짜는 **주말(토·일)**이므로, **주중 특전**은 이미 종료되었거나 지급 대상이 아닐 수 있습니다."
        else:
            goods_matched = True
            goods_bonus = raw_bonus

    congestion_score = min(100, max(5, base_score + goods_bonus))

    st.divider()
    col1, col2, col3 = st.columns(3)
    day_label = "주말" if is_weekend_day else "주중"
    col1.metric(f"권역 예상 {day_label} 관객 수", f"{pred_region_audience:,}명")
    col2.metric("선택 극장 예상 방문 규모", f"{estimated_theater_audience:,}명")
    col3.metric(
        "선택 극장 매진 위험도",
        f"{congestion_score}%",
        delta=f"{goods_schedule.split(' ')[0]} 가중 +{goods_bonus}%" if goods_matched else "특전 미적용",
        delta_color="inverse" if goods_matched else "off"
    )

    st.subheader(f"📍 [{selected_theater}] 예매 분석 및 실패 방지 가이드")
    st.progress(congestion_score / 100)

    if mismatch_msg:
        st.warning(mismatch_msg)
    elif goods_matched:
        st.info(
            f"🎁 **[{goods_schedule}] 적용 ({goods_type}):** "
            f"특전 수령 목적 관객이 집중되어 일반 회차보다 매진 위험도가 **+{goods_bonus}%** 상승합니다."
        )

    if congestion_score >= 75:
        st.error(f"🚨 **[매진·특전 소진 위험 높음]** '{selected_theater}'에서 '{selected_movie}' 예매 실패 가능성이 높습니다.")
        st.info(
            "💡 **예매 실패 방지 대안 추천**\n"
            "- **시간대 전략:** 특전 수령이 목적이라면 해당 요일 **조조(1회차)** 예매를 추천합니다.\n"
            "- **요일 분산:** 특전이 필요 없다면 **주중 특전/주말 특전 시작일을 피한 일반 회차**로 이동하면 훨씬 여유롭습니다.\n"
            "- **극장 분산:** 중심 상권 대형관 대신 권역 내 다른 등록 극장의 회차를 확인해 보세요."
        )
    elif congestion_score >= 45:
        st.warning("⚠️ **[보통 혼잡]** 예매는 가능하나 인기 시간대와 선착순 특전 수량은 조기 마감될 수 있습니다.")
        st.info("💡 **추천 팁:** 상영 1~2일 전 사전 예매 및 극장 앱 내 특전 잔여 수량 확인을 권장합니다.")
    else:
        st.success(f"✨ **[여유로움]** '{selected_theater}'에서는 비교적 여유롭게 좌석과 특전을 확보할 수 있습니다.")

    with st.expander("📊 모델 성능 평가, 공식 극장 목록 및 학습 데이터 요약"):
        st.write(f"- **결정계수 ($R^2$):** `{r2:.3f}` / **평균절대오차 (MAE):** `{int(mae):,}명`")
        st.write(f"- **등록 극장 수({selected_region}):** `{num_theaters}개관`")
        st.write("- **적용 파이프라인:** `StandardScaler` → `PolynomialFeatures(degree=2)` → `Ridge(alpha=1.0)` + 주말·주중 특전 수요 가중치 보정")
        st.dataframe(movie_df[["date", "movie_name", "screen_count", "show_count", "audience_count"]].head(10), use_container_width=True)
