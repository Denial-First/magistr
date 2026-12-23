"""Timing helpers shared by the benchmark entry points."""

from statistics import mean, stdev
from time import perf_counter


def timed_call(operation, *args, **kwargs):
    started = perf_counter()
    result = operation(*args, **kwargs)
    return result, perf_counter() - started


def timed_repeats(operation, *args, repeats, **kwargs):
    if repeats < 1:
        raise ValueError("The number of timing repetitions must be positive.")
    result, seconds = timed_call(operation, *args, **kwargs)
    durations = [seconds]
    for _ in range(repeats - 1):
        del result
        result, seconds = timed_call(operation, *args, **kwargs)
        durations.append(seconds)

    return result, {
        "runs_seconds": durations,
        "mean_seconds": mean(durations),
        "std_seconds": stdev(durations) if repeats > 1 else None,
        "repeats": repeats,
    }


def timed_fit(make_model, fit_model, warm_up):
    # Fit a disposable model so the measured model starts unfitted.
    warm_up(make_model())
    model, init_seconds = timed_call(make_model)
    labels, fit_seconds = timed_call(fit_model, model)
    return model, labels, {
        "algorithm_init_seconds": init_seconds,
        "fit_seconds": fit_seconds,
    }


def timed_topic_fit(name, make_model, messages, vectors):
    warm_documents = [
        "спорт команда тренування матч",
        "музика виставка мистецтво концерт",
    ] * 16
    if name == "lda":
        return timed_fit(
            make_model,
            lambda model: model.fit_predict(messages),
            lambda model: model.fit_predict(warm_documents),
        )
    return timed_fit(
        make_model,
        lambda model: model.fit_predict(messages, embeddings=vectors),
        lambda model: model.fit_predict(warm_documents[:len(vectors)], embeddings=vectors[:32]),
    )
