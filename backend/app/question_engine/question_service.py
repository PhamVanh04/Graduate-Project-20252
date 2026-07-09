from question_engine.main_engine import generate_questions

def generate(raw_input, shap_contribs):
    return generate_questions(
        raw_input=raw_input,
        shap_contribs=shap_contribs,
        top_k=10
    )