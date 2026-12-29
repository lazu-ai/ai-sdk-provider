import { timingSafeEqual } from 'node:crypto'
import { streamText } from 'ai'
import { lazu } from '@lazu-ai/ai-sdk-provider'

export const runtime = 'nodejs'

export async function POST(request: Request) {
  // Replace the demo access token with your own server-side session and quota checks.
  const secret = process.env.DEMO_ACCESS_TOKEN
  if (!secret) return new Response('Demo disabled', { status: 503 })
  const actual = Buffer.from(request.headers.get('authorization') ?? '')
  const expected = Buffer.from('Bearer ' + secret)
  if (actual.length !== expected.length || !timingSafeEqual(actual, expected)) {
    return new Response('Unauthorized', { status: 401 })
  }
  const length = Number(request.headers.get('content-length'))
  if (!Number.isSafeInteger(length) || length <= 0 || length > 8192) {
    return new Response('Expected a small JSON body', { status: 413 })
  }
  const body = await request.json().catch(() => null)
  if (typeof body?.prompt !== 'string' || !body.prompt.trim() || body.prompt.length > 2000) {
    return new Response('Invalid prompt', { status: 400 })
  }
  return streamText({
    model: lazu(process.env.LAZU_MODEL ?? 'deepseek-flash'),
    prompt: body.prompt,
    maxOutputTokens: 512,
    maxRetries: 0,
    abortSignal: request.signal,
    onError: () => console.error('Text stream interrupted'),
  }).toTextStreamResponse()
}
