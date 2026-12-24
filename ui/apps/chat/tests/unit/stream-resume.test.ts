import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

// node env unit project has no DOM, install a minimal localStorage backed by a Map
beforeAll(() => {
	const store = new Map<string, string>();
	const polyfill: Storage = {
		clear: () => store.clear(),
		getItem: (k) => (store.has(k) ? store.get(k)! : null),
		key: (i) => Array.from(store.keys())[i] ?? null,
		get length() {
			return store.size;
		},
		removeItem: (k) => {
			store.delete(k);
		},
		setItem: (k, v) => {
			store.set(k, String(v));
		}
	};

	(globalThis as unknown as { localStorage: Storage }).localStorage = polyfill;
});

import { STREAM_RESUME_LOCALSTORAGE_KEY_PREFIX } from '#lib/constants/index.ts';
import { StreamConnectionState } from '#lib/enums/chat.enums.ts';
import { ChatService } from '#lib/services/chat.service.ts';

describe('ChatService stream resume', () => {
	beforeEach(() => {
		localStorage.clear();
	});
	afterEach(() => {
		localStorage.clear();
	});

	it('returns null when no state exists for the conversation', () => {
		expect(ChatService.getStreamState('conv-a')).toBeNull();
	});

	it('saves and reads back the byte count', () => {
		ChatService.saveStreamState('conv-a', 4242);
		const got = ChatService.getStreamState('conv-a');

		expect(got).not.toBeNull();
		expect(got!.bytesReceived).toBe(4242);
		expect(typeof got!.updatedAt).toBe('number');
	});

	it('overwrites the previous byte count on a new save for the same conversation', () => {
		ChatService.saveStreamState('conv-a', 100);
		ChatService.saveStreamState('conv-a', 200);
		const got = ChatService.getStreamState('conv-a');

		expect(got!.bytesReceived).toBe(200);
	});

	it('keeps states for distinct conversations isolated', () => {
		ChatService.saveStreamState('conv-a', 10);
		ChatService.saveStreamState('conv-b', 20);
		expect(ChatService.getStreamState('conv-a')!.bytesReceived).toBe(10);
		expect(ChatService.getStreamState('conv-b')!.bytesReceived).toBe(20);
	});

	it('clears the state for a given conversation', () => {
		ChatService.saveStreamState('conv-a', 10);
		ChatService.clearStreamState('conv-a');
		expect(ChatService.getStreamState('conv-a')).toBeNull();
	});

	it('ignores empty conversation id on save', () => {
		ChatService.saveStreamState('', 1);
		expect(ChatService.getStreamState('')).toBeNull();
	});

	it('returns null on corrupted storage payload', () => {
		localStorage.setItem(`${STREAM_RESUME_LOCALSTORAGE_KEY_PREFIX}conv-a`, '{not-json');
		expect(ChatService.getStreamState('conv-a')).toBeNull();
	});

	it('persists the model alongside the byte count', () => {
		ChatService.saveStreamState('conv-a', 10, 'model-x');
		expect(ChatService.getStreamState('conv-a')!.model).toBe('model-x');
	});

	it('stores a null model when none is provided', () => {
		ChatService.saveStreamState('conv-a', 10);
		expect(ChatService.getStreamState('conv-a')!.model).toBeNull();
	});

	it('overwrites the model on a new save for the same conversation', () => {
		ChatService.saveStreamState('conv-a', 10, 'model-x');
		ChatService.saveStreamState('conv-a', 20, 'model-y');
		expect(ChatService.getStreamState('conv-a')!.model).toBe('model-y');
	});

	describe('throttled saves (per-chunk path)', () => {
		// unique conversation ids: the throttle tracker is module state and
		// outlives beforeEach's localStorage.clear()
		let counter = 0;

		const freshConv = () => `conv-throttle-${++counter}`;

		it('writes immediately when no write was recorded for the conversation', () => {
			const conv = freshConv();

			ChatService.saveStreamStateThrottled(conv, 100);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(100);
		});

		it('holds a save pending when it lands inside the interval, flush forces it out', () => {
			const conv = freshConv();

			ChatService.saveStreamStateThrottled(conv, 100);
			ChatService.saveStreamStateThrottled(conv, 200);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(100);

			ChatService.flushStreamState(conv);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(200);
		});

		it('flush is a no-op when nothing is pending', () => {
			const conv = freshConv();

			ChatService.saveStreamStateThrottled(conv, 100);
			ChatService.flushStreamState(conv);
			ChatService.flushStreamState(conv);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(100);
		});

		it('an immediate save resets the throttle window', () => {
			const conv = freshConv();

			ChatService.saveStreamStateThrottled(conv, 100);
			ChatService.saveStreamState(conv, 150);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(150);

			ChatService.saveStreamStateThrottled(conv, 200);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(150);

			ChatService.flushStreamState(conv);
			expect(ChatService.getStreamState(conv)!.bytesReceived).toBe(200);
		});

		it('clearStreamState drops the pending throttled state', () => {
			const conv = freshConv();

			ChatService.saveStreamStateThrottled(conv, 100);
			ChatService.saveStreamStateThrottled(conv, 200);
			ChatService.clearStreamState(conv);
			expect(ChatService.getStreamState(conv)).toBeNull();

			ChatService.flushStreamState(conv);
			expect(ChatService.getStreamState(conv)).toBeNull();
		});
	});

	describe('resumeStreamIdentity', () => {
		it('appends the persisted model so the resume key matches the frozen POST identity', () => {
			ChatService.saveStreamState('conv-a', 10, 'model-x');
			expect(
				ChatService.resumeStreamIdentity('conv-a', ChatService.getStreamState('conv-a'), 'dropdown')
			).toBe('conv-a::model-x');
		});

		it('keeps the bare conv id when the persisted model is null', () => {
			ChatService.saveStreamState('conv-a', 10);
			expect(
				ChatService.resumeStreamIdentity('conv-a', ChatService.getStreamState('conv-a'), 'dropdown')
			).toBe('conv-a');
		});

		it('falls back to the current model only when no state is persisted', () => {
			expect(ChatService.resumeStreamIdentity('conv-a', null, 'dropdown')).toBe('conv-a::dropdown');
		});

		it('ignores the fallback when a state exists, the persisted value is authoritative', () => {
			ChatService.saveStreamState('conv-a', 10, 'model-x');
			expect(
				ChatService.resumeStreamIdentity('conv-a', ChatService.getStreamState('conv-a'), 'dropdown')
			).toBe('conv-a::model-x');
		});

		it('falls back when a legacy state has no model field', () => {
			localStorage.setItem(
				`${STREAM_RESUME_LOCALSTORAGE_KEY_PREFIX}conv-a`,
				JSON.stringify({ bytesReceived: 10, updatedAt: 1 })
			);
			expect(
				ChatService.resumeStreamIdentity('conv-a', ChatService.getStreamState('conv-a'), 'dropdown')
			).toBe('conv-a::dropdown');
		});
	});

	describe('connection state', () => {
		// the banner shows "Reconnecting..." while the state is RESUMING, so every way out of a
		// reconnect must report a state other than RESUMING
		const { STREAMING, RESUMING, LOST } = StreamConnectionState;
		const sse = (payload: unknown) => new TextEncoder().encode(`data: ${JSON.stringify(payload)}\n\n`);
		const text = (content: string) => sse({ choices: [{ delta: { content } }] });
		const DONE = new TextEncoder().encode('data: [DONE]\n\n');
		const wire = (...frames: Uint8Array[]) =>
			new Response(
				new ReadableStream<Uint8Array>({
					start(controller) {
						for (const frame of frames) controller.enqueue(frame);
						controller.close();
					}
				}),
				{ status: 200 }
			);
		// the stream ends after one chunk and no [DONE], which is what a dropped socket looks like
		const droppedAfter = (content: string) => wire(text(content));
		// private waits: reached loosely so no test waits on a network or a backoff timer
		const internals = ChatService as unknown as {
			waitUntilReachable: (signal?: AbortSignal) => Promise<void>;
		};
		// the throttled-save tracker is module state, so every test names its own conversation
		let counter = 0;

		async function statesOf(
			response: Response,
			signal: AbortSignal,
			hooks: { onChunk?: (chunk: string) => void; onError?: (error: Error) => void } = {}
		): Promise<StreamConnectionState[]> {
			const states: StreamConnectionState[] = [];
			await ChatService.handleStreamResponse(
				response,
				hooks.onChunk,
				undefined,
				hooks.onError,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				`conv-connection-state-${++counter}`,
				signal,
				(state) => states.push(state)
			);
			return states;
		}

		afterEach(() => {
			vi.restoreAllMocks();
		});

		it('a healthy stream that is aborted never reports RESUMING', async () => {
			const controller = new AbortController();

			const states = await statesOf(droppedAfter('par'), controller.signal, {
				onChunk: () => controller.abort()
			});

			expect(states).toEqual([STREAMING]);
		});

		it('an abort during the reconnect request leaves RESUMING', async () => {
			const controller = new AbortController();
			vi.spyOn(internals, 'waitUntilReachable').mockResolvedValue(undefined);
			vi.spyOn(ChatService, 'resumeStream').mockImplementation(async () => {
				controller.abort();
				return new Response(null, { status: 200 });
			});

			const states = await statesOf(droppedAfter('par'), controller.signal);

			expect(states).toEqual([STREAMING, RESUMING, STREAMING]);
		});

		it('an abort while waiting for the network leaves RESUMING and skips the request', async () => {
			const controller = new AbortController();
			vi.spyOn(internals, 'waitUntilReachable').mockImplementation(async () => {
				controller.abort();
			});
			const resume = vi.spyOn(ChatService, 'resumeStream');

			const states = await statesOf(droppedAfter('par'), controller.signal);

			expect(states).toEqual([STREAMING, RESUMING, STREAMING]);
			expect(resume).not.toHaveBeenCalled();
		});

		it('a session the server no longer has ends LOST with an error', async () => {
			const errors: Error[] = [];
			vi.spyOn(internals, 'waitUntilReachable').mockResolvedValue(undefined);
			vi.spyOn(ChatService, 'resumeStream').mockResolvedValue(new Response(null, { status: 404 }));

			const states = await statesOf(droppedAfter('par'), new AbortController().signal, {
				onError: (error) => errors.push(error)
			});

			expect(states).toEqual([STREAMING, RESUMING, LOST]);
			expect(errors.map((error) => error.message)).toEqual([
				'Stream connection lost and its session is gone'
			]);
		});

		it('a reconnect that delivers data reports STREAMING again, on every reconnect', async () => {
			vi.spyOn(internals, 'waitUntilReachable').mockResolvedValue(undefined);
			vi.spyOn(ChatService, 'resumeStream')
				.mockResolvedValueOnce(wire(text('tial')))
				.mockResolvedValueOnce(wire(DONE));

			const states = await statesOf(droppedAfter('par'), new AbortController().signal);

			// the second RESUMING is the short segment ending before [DONE] arrives
			expect(states).toEqual([STREAMING, RESUMING, STREAMING, RESUMING, STREAMING]);
		});
	});
});
