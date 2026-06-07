import ast
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    import joblib
except ImportError:
    joblib = None


st.set_page_config(
    page_title="Food & Recipe Recommender",
    layout="wide",
)

DEFAULT_BUNDLE_PATH = Path("artifacts/deployment_bundle.pkl")
BUNDLE_PATH = Path(os.getenv("MODEL_BUNDLE_PATH", DEFAULT_BUNDLE_PATH))
DEFAULT_DATASET_CATALOG_PATH = Path("artifacts/food_dataset_catalog.pkl")
DATASET_CATALOG_PATH = Path(
    os.getenv("DATASET_CATALOG_PATH", DEFAULT_DATASET_CATALOG_PATH)
)

DERIVED_INGREDIENT_TERMS = {
    "bouillon",
    "broth",
    "extract",
    "flour",
    "juice",
    "noodle",
    "oil",
    "paste",
    "powder",
    "salt",
    "sauce",
    "seasoning",
    "stock",
    "syrup",
    "vinegar",
    "wine",
}


def simple_stem(token):
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)]
    return token


def normalize_text(value):
    tokens = re.findall(r"[a-z]+", str(value).lower())
    return " ".join(simple_stem(token) for token in tokens)


def ensure_list(value):
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        return parsed if isinstance(parsed, list) else [str(value)]
    except (ValueError, SyntaxError):
        return [part.strip() for part in str(value).split(",") if part.strip()]


def query_ingredient_phrases(query):
    parts = re.split(r"[,;\n]+", str(query))
    return [part.strip() for part in parts if normalize_text(part)]


def ingredient_matches(query_ingredient, recipe_ingredient):
    query_tokens = set(normalize_text(query_ingredient).split())
    recipe_tokens = set(normalize_text(recipe_ingredient).split())
    if not query_tokens or not query_tokens.issubset(recipe_tokens):
        return False

    # A plain food should not be treated as one of its derived products:
    # "rice" matches "white rice", but not "rice vinegar".
    if len(query_tokens) == 1:
        extra_tokens = recipe_tokens - query_tokens
        if extra_tokens & DERIVED_INGREDIENT_TERMS:
            return False
    return True


def recipe_matches_all_ingredients(query, ingredient_list):
    requested = query_ingredient_phrases(query)
    available = ensure_list(ingredient_list)
    return bool(requested) and all(
        any(ingredient_matches(item, recipe_item) for recipe_item in available)
        for item in requested
    )


@st.cache_resource(show_spinner="Loading the trained recommendation model...")
def load_bundle(path):
    if joblib is None:
        raise ImportError("joblib is required to load the trained model.")
    return joblib.load(path)


def build_anonymous_features(recipes, query_similarity, bundle):
    feature_columns = bundle["feature_columns"]
    global_mean = bundle["global_mean_rating"]
    default_user_count = bundle["default_user_count"]

    features = pd.DataFrame(index=recipes.index)
    features["content_similarity"] = query_similarity
    features["user_mean_rating"] = global_mean
    features["log_user_rating_count"] = np.log1p(default_user_count)
    features["recipe_mean_rating"] = recipes["recipe_mean_rating"].fillna(global_mean)
    features["log_recipe_rating_count"] = np.log1p(
        recipes["recipe_rating_count"].fillna(0)
    )
    features["calories"] = recipes["calories"].fillna(0)
    features["log_minutes"] = np.log1p(recipes["minutes"].fillna(0).clip(lower=0))
    features["n_steps"] = recipes["n_steps"].fillna(0)
    features["n_ingredients"] = recipes["n_ingredients"].fillna(0)
    return features[feature_columns].replace([np.inf, -np.inf], 0).fillna(0)


def matched_ingredients(query, ingredient_list):
    matches = []
    available = ensure_list(ingredient_list)
    for requested in query_ingredient_phrases(query):
        for recipe_item in available:
            if ingredient_matches(requested, recipe_item):
                if str(recipe_item) not in matches:
                    matches.append(str(recipe_item))
                break
    return matches


def recommend(
    bundle,
    ingredients,
    cuisine,
    calorie_range,
    max_minutes,
    model_name,
    top_k,
):
    recipes = bundle["recipes"].copy()
    recipe_tfidf = bundle["recipe_tfidf"]
    tfidf = bundle["tfidf"]

    query_vector = tfidf.transform([normalize_text(ingredients)])
    similarities = (recipe_tfidf @ query_vector.T).toarray().ravel()
    recipes["query_similarity"] = similarities

    low_calorie, high_calorie = calorie_range
    mask = recipes["calories"].between(low_calorie, high_calorie)
    mask &= recipes["ingredient_list"].apply(
        lambda values: recipe_matches_all_ingredients(ingredients, values)
    )
    if max_minutes is not None:
        mask &= recipes["minutes"].fillna(np.inf) <= max_minutes
    if cuisine != "Any cuisine":
        mask &= recipes["tag_text"].str.contains(
            normalize_text(cuisine), case=False, na=False, regex=False
        )

    filtered = recipes.loc[mask].copy()
    if filtered.empty:
        return filtered

    candidate_count = min(max(top_k * 30, 150), len(filtered))
    filtered = filtered.nlargest(candidate_count, "query_similarity")
    candidate_similarities = filtered["query_similarity"].to_numpy()

    model = bundle["models"][model_name]
    model_features = build_anonymous_features(
        filtered, candidate_similarities, bundle
    )
    filtered["preference_probability"] = model.predict_proba(model_features)[:, 1]
    filtered["final_score"] = (
        0.60 * filtered["query_similarity"]
        + 0.40 * filtered["preference_probability"]
    )
    filtered["matched_ingredients"] = filtered["ingredient_list"].apply(
        lambda values: matched_ingredients(ingredients, values)
    )
    return filtered.nlargest(top_k, "final_score")


def dataset_recommend(
    catalog,
    ingredients,
    cuisine,
    calorie_range,
    max_minutes,
    top_k,
):
    recipes = catalog["recipes"].copy()
    query_vector = catalog["tfidf"].transform([normalize_text(ingredients)])
    similarities = (catalog["recipe_tfidf"] @ query_vector.T).toarray().ravel()
    recipes["query_similarity"] = similarities

    low_calorie, high_calorie = calorie_range
    mask = recipes["calories"].between(low_calorie, high_calorie)
    mask &= recipes["ingredient_list"].apply(
        lambda values: recipe_matches_all_ingredients(ingredients, values)
    )
    mask &= recipes["minutes"].fillna(np.inf) <= max_minutes
    if cuisine != "Any cuisine":
        mask &= recipes["tag_text"].str.contains(
            normalize_text(cuisine), case=False, na=False, regex=False
        )

    recipes = recipes.loc[mask].copy()
    if recipes.empty:
        return recipes

    rating_score = recipes["recipe_mean_rating"].fillna(0).clip(0, 5) / 5
    popularity_score = np.log1p(recipes["recipe_rating_count"].fillna(0))
    maximum_popularity = popularity_score.max()
    if maximum_popularity > 0:
        popularity_score = popularity_score / maximum_popularity

    recipes["preference_probability"] = (
        0.75 * rating_score + 0.25 * popularity_score
    )
    recipes["final_score"] = (
        0.72 * recipes["query_similarity"]
        + 0.28 * recipes["preference_probability"]
    )
    recipes["matched_ingredients"] = recipes["ingredient_list"].apply(
        lambda values: matched_ingredients(ingredients, values)
    )
    return recipes.nlargest(top_k, "final_score")


PREVIEW_RECIPES = pd.DataFrame(
    [
        {
            "name": "Garlic Chicken Rice Bowl",
            "ingredient_list": [
                "chicken breast",
                "garlic",
                "rice",
                "soy sauce",
                "green onion",
            ],
            "tag_text": "asian dinner rice chicken",
            "calories": 520,
            "minutes": 40,
            "recipe_mean_rating": 4.6,
        },
        {
            "name": "Lemon Herb Chicken",
            "ingredient_list": [
                "chicken breast",
                "garlic",
                "lemon",
                "olive oil",
                "mixed herbs",
            ],
            "tag_text": "healthy dinner chicken",
            "calories": 390,
            "minutes": 35,
            "recipe_mean_rating": 4.5,
        },
        {
            "name": "Vegetable Fried Rice",
            "ingredient_list": [
                "rice",
                "garlic",
                "carrot",
                "peas",
                "egg",
                "soy sauce",
            ],
            "tag_text": "asian vegetarian rice",
            "calories": 440,
            "minutes": 30,
            "recipe_mean_rating": 4.4,
        },
        {
            "name": "Creamy Garlic Pasta",
            "ingredient_list": [
                "pasta",
                "garlic",
                "cream",
                "parmesan cheese",
                "black pepper",
            ],
            "tag_text": "italian pasta dinner",
            "calories": 610,
            "minutes": 25,
            "recipe_mean_rating": 4.3,
        },
        {
            "name": "Chicken Tomato Pasta",
            "ingredient_list": [
                "chicken breast",
                "pasta",
                "tomato",
                "garlic",
                "onion",
            ],
            "tag_text": "italian pasta chicken",
            "calories": 580,
            "minutes": 50,
            "recipe_mean_rating": 4.5,
        },
        {
            "name": "Garlic Egg Rice",
            "ingredient_list": [
                "rice",
                "garlic",
                "egg",
                "butter",
                "green onion",
            ],
            "tag_text": "quick rice breakfast",
            "calories": 410,
            "minutes": 20,
            "recipe_mean_rating": 4.2,
        },
        {
            "name": "Mediterranean Chicken Salad",
            "ingredient_list": [
                "chicken breast",
                "lettuce",
                "tomato",
                "cucumber",
                "olive oil",
            ],
            "tag_text": "mediterranean healthy salad chicken",
            "calories": 360,
            "minutes": 30,
            "recipe_mean_rating": 4.6,
        },
        {
            "name": "Spicy Chicken Stir Fry",
            "ingredient_list": [
                "chicken breast",
                "garlic",
                "bell pepper",
                "chili sauce",
                "onion",
            ],
            "tag_text": "asian spicy chicken dinner",
            "calories": 470,
            "minutes": 35,
            "recipe_mean_rating": 4.4,
        },
    ]
)


def preview_recommend(
    ingredients,
    cuisine,
    calorie_range,
    max_minutes,
    top_k,
):
    recipes = PREVIEW_RECIPES.copy()
    query_tokens = set(normalize_text(ingredients).split())

    def overlap_score(values):
        recipe_tokens = set(normalize_text(" ".join(ensure_list(values))).split())
        return len(query_tokens & recipe_tokens) / max(len(query_tokens), 1)

    recipes["query_similarity"] = recipes["ingredient_list"].apply(overlap_score)
    low_calorie, high_calorie = calorie_range
    mask = recipes["calories"].between(low_calorie, high_calorie)
    mask &= recipes["ingredient_list"].apply(
        lambda values: recipe_matches_all_ingredients(ingredients, values)
    )
    mask &= recipes["minutes"] <= max_minutes
    if cuisine != "Any cuisine":
        mask &= recipes["tag_text"].str.contains(
            normalize_text(cuisine), case=False, na=False, regex=False
        )

    recipes = recipes.loc[mask].copy()
    if recipes.empty:
        return recipes

    recipes["preference_probability"] = recipes["recipe_mean_rating"] / 5
    recipes["final_score"] = (
        0.70 * recipes["query_similarity"]
        + 0.30 * recipes["preference_probability"]
    )
    recipes["matched_ingredients"] = recipes["ingredient_list"].apply(
        lambda values: matched_ingredients(ingredients, values)
    )
    return recipes.nlargest(top_k, "final_score")


st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    .recipe-card {
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.85rem;
        background: #ffffff;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .score-label {color: #475569; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Personalized Food & Recipe Recommender")
st.caption(
    "Find recipes using your available ingredients, preferred cuisine, "
    "calorie range, and cooking-time limit."
)

trained_mode = BUNDLE_PATH.exists()
dataset_mode = not trained_mode and DATASET_CATALOG_PATH.exists()
preview_mode = not trained_mode and not dataset_mode
bundle = None

if preview_mode:
    st.warning(
        "Preview mode: the trained Colab model has not been added yet. "
        "Recommendations currently use a small sample catalog and transparent "
        "ingredient matching."
    )
    models = ["Preview ingredient matcher"]
    default_model_index = 0
elif dataset_mode:
    try:
        bundle = load_bundle(DATASET_CATALOG_PATH)
        st.success(
            f"Real dataset mode: using {len(bundle['recipes']):,} Food.com recipes "
            "with TF-IDF ingredient matching and historical ratings."
        )
        models = ["Food.com TF-IDF + rating"]
        default_model_index = 0
    except Exception as error:
        st.error("The prepared Food.com dataset catalog could not be loaded.")
        st.exception(error)
        st.stop()
else:
    try:
        bundle = load_bundle(BUNDLE_PATH)
        models = list(bundle["models"].keys())
        default_model = bundle.get("selected_model_name", models[0])
        default_model_index = models.index(default_model) if default_model in models else 0
    except Exception as error:
        st.error("The trained model bundle could not be loaded.")
        st.exception(error)
        st.stop()

with st.sidebar:
    st.header("Preferences")
    cuisine = st.text_input(
        "Cuisine or recipe tag",
        placeholder="Example: Italian, Asian, vegetarian",
    )
    cuisine = cuisine.strip() or "Any cuisine"
    calorie_range = st.slider(
        "Calories per recipe",
        min_value=0,
        max_value=2000,
        value=(0, 700),
        step=50,
    )
    max_minutes = st.slider(
        "Maximum cooking time",
        min_value=10,
        max_value=240,
        value=90,
        step=10,
    )
    top_k = st.slider("Number of recommendations", 3, 10, 5)
    model_name = st.selectbox(
        "Preference model",
        models,
        index=default_model_index,
        help="The default is the model selected using validation F1 score.",
    )

with st.form("recommendation_form"):
    ingredients = st.text_area(
        "What ingredients do you have?",
        value="chicken, garlic, rice",
        height=110,
        help=(
            "Separate ingredients with commas. Every returned recipe must contain "
            "all ingredients you enter."
        ),
    )
    submitted = st.form_submit_button(
        "Recommend recipes", type="primary", use_container_width=True
    )

if submitted:
    if not normalize_text(ingredients):
        st.warning("Please enter at least one ingredient.")
        st.stop()

    with st.spinner("Finding suitable recipes..."):
        if preview_mode:
            recommendations = preview_recommend(
                ingredients=ingredients,
                cuisine=cuisine,
                calorie_range=calorie_range,
                max_minutes=max_minutes,
                top_k=top_k,
            )
        elif dataset_mode:
            recommendations = dataset_recommend(
                catalog=bundle,
                ingredients=ingredients,
                cuisine=cuisine,
                calorie_range=calorie_range,
                max_minutes=max_minutes,
                top_k=top_k,
            )
        else:
            recommendations = recommend(
                bundle=bundle,
                ingredients=ingredients,
                cuisine=cuisine,
                calorie_range=calorie_range,
                max_minutes=max_minutes,
                model_name=model_name,
                top_k=top_k,
            )

    if recommendations.empty:
        st.warning(
            "No recipes contain all the ingredients you entered within the selected "
            "filters. Try fewer ingredients, a wider calorie range, a longer cooking "
            "time, or remove the cuisine filter."
        )
    else:
        st.subheader("Recommended recipes")
        if preview_mode:
            st.caption(
                "Preview ranking uses ingredient overlap and historical sample ratings."
            )
        elif dataset_mode:
            st.caption(
                "Ranked with TF-IDF ingredient relevance, Food.com ratings, "
                "and recipe popularity."
            )
        else:
            st.caption(
                f"Ranked with TF-IDF ingredient relevance and {model_name} "
                "preference probability."
            )

        for rank, row in enumerate(recommendations.itertuples(), start=1):
            matched = ", ".join(row.matched_ingredients)
            ingredients_preview = ", ".join(ensure_list(row.ingredient_list))
            cooking_steps = ensure_list(
                getattr(row, "step_list", getattr(row, "steps", []))
            )
            col_main, col_score = st.columns([4, 1])
            with col_main:
                st.markdown(f"### {rank}. {str(row.name).title()}")
                st.write(
                    f"**Why recommended:** contains all requested ingredients "
                    f"({matched}); "
                    f"historical rating {row.recipe_mean_rating:.2f}/5."
                )
                st.write(f"**Ingredients:** {ingredients_preview}")
                if cooking_steps:
                    with st.expander("View cooking instructions"):
                        for step_number, step in enumerate(cooking_steps, start=1):
                            st.markdown(f"**{step_number}.** {step}")
                else:
                    st.caption(
                        "Cooking instructions are unavailable in this preview artifact."
                    )
            with col_score:
                st.metric("Calories", f"{row.calories:.0f}")
                st.metric("Minutes", f"{row.minutes:.0f}")
                st.metric("Match score", f"{row.final_score:.1%}")
            st.divider()

with st.expander("How the recommendation works"):
    if preview_mode:
        st.write(
            "This local preview uses a small built-in catalog so the interface can "
            "be tested before model training finishes. Run the Colab notebook and "
            "place deployment_bundle.pkl in the artifacts folder to activate "
            "TF-IDF retrieval and classifier reranking."
        )
    elif dataset_mode:
        st.write(
            "The website is using the prepared Food.com catalog. TF-IDF retrieves "
            "recipes whose ingredients resemble the user input, then historical "
            "rating and popularity scores help rank the candidates. After the full "
            "Colab model is exported, the app automatically upgrades to classifier "
            "reranking."
        )
    else:
        st.write(
            "The system first retrieves recipes with ingredients similar to your input "
            "using TF-IDF. A classical machine-learning classifier then estimates "
            "preference from similarity, recipe ratings, calories, preparation time, "
            "steps, and ingredient count. The two scores are blended for the final rank."
        )
    st.caption(
        "Recommendations are informational and are not medical or dietary advice. "
        "Always check ingredients for allergies."
    )
