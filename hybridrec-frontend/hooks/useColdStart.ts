import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { ColdStartResponse, Movie, QuizQuestion } from "@/lib/types";

type QuizState =
	| { step: "loading" }
	| {
			step: "question";
			questionIndex: number;
			questions: QuizQuestion[];
			answers: number[];
			touched: boolean[];
	  }
	| { step: "fetching"; questions: QuizQuestion[]; answers: number[] }
	| {
			step: "results";
			questions: QuizQuestion[];
			answers: number[];
			recommendations: Movie[];
			fallback: boolean;
			latencyMs: number | null;
			pseudoVectorNorm: number | null;
	  }
	| { step: "error"; message: string };

type UseColdStartResult = {
	state: QuizState;
	chooseAnswer: (value: number) => void;
	skip: () => void;
	back: () => void;
	reset: () => void;
};

const QUIZ_LENGTH = 5;
const RECOMMENDATIONS_COUNT = 16;

function sanitizeAnswers(answers: number[]) {
	return answers.map((value) => (value === 0 || value === 0.5 || value === 1 ? value : 0.5));
}

export function useColdStart(): UseColdStartResult {
	const [state, setState] = useState<QuizState>({ step: "loading" });
	const loadId = useRef(0);
	const submitId = useRef(0);

	const loadQuestions = useCallback(() => {
		const current = ++loadId.current;
		setState({ step: "loading" });

		api.coldStartQuestions()
			.then((payload) => {
				if (current !== loadId.current) return;
				if (!payload.questions.length) {
					setState({ step: "error", message: "No quiz questions are available." });
					return;
				}

				const total = payload.total ?? payload.questions.length ?? QUIZ_LENGTH;
				const answers = Array.from({ length: total }, () => 0.5);
				const touched = Array.from({ length: total }, () => false);

				setState({
					step: "question",
					questionIndex: 0,
					questions: payload.questions,
					answers,
					touched,
				});
			})
			.catch((err: Error) => {
				if (current !== loadId.current) return;
				setState({
					step: "error",
					message: err.message || "Unable to load quiz questions.",
				});
			});
	}, []);

	const submitAnswers = useCallback((answers: number[], questions: QuizQuestion[]) => {
		const current = ++submitId.current;
		const payload = sanitizeAnswers(answers);

		setState({ step: "fetching", questions, answers: payload });

		api.coldStart(payload, RECOMMENDATIONS_COUNT)
			.then((response: ColdStartResponse) => {
				if (current !== submitId.current) return;
				setState({
					step: "results",
					questions,
					answers: payload,
					recommendations: response.recommendations,
					fallback: response.fallback,
					latencyMs: response.latency_ms ?? null,
					pseudoVectorNorm: response.pseudo_vector_norm ?? null,
				});
			})
			.catch((err: Error) => {
				if (current !== submitId.current) return;
				setState({
					step: "error",
					message: err.message || "Unable to load recommendations.",
				});
			});
	}, []);

	const chooseAnswer = useCallback(
		(value: number) => {
			if (state.step !== "question") return;

			const answers = [...state.answers];
			const touched = [...state.touched];
			answers[state.questionIndex] = value;
			touched[state.questionIndex] = true;

			if (state.questionIndex < state.questions.length - 1) {
				setState({
					...state,
					answers,
					touched,
					questionIndex: state.questionIndex + 1,
				});
				return;
			}

			submitAnswers(answers, state.questions);
		},
		[state, submitAnswers],
	);

	const skip = useCallback(() => {
		chooseAnswer(0.5);
	}, [chooseAnswer]);

	const back = useCallback(() => {
		if (state.step !== "question") return;
		setState({
			...state,
			questionIndex: Math.max(0, state.questionIndex - 1),
		});
	}, [state]);

	const reset = useCallback(() => {
		loadQuestions();
	}, [loadQuestions]);

	useEffect(() => {
		loadQuestions();
	}, [loadQuestions]);

	return { state, chooseAnswer, skip, back, reset };
}
