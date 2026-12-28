import { afterAll, expect, test } from 'bun:test';
import { Client, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import { handleRequest } from './server';

const externalUrl = Bun.env.MCP_TEST_URL;
const server = externalUrl ? undefined : Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: handleRequest });
afterAll(() => server?.stop(true));

test('MCP exposes block analysis tools over Streamable HTTP', async () => {
  const client = new Client({ name: 'block-lab-smoke', version: '1.0.0' });
  const endpoint = externalUrl ? new URL('/mcp', externalUrl) : new URL('/mcp', server!.url);
  await client.connect(new StreamableHTTPClientTransport(endpoint));

  const tools = await client.listTools();
  expect(tools.tools.map((tool) => tool.name).sort()).toEqual([
    'analyze_block',
    'get_block_metadata',
    'get_block_size',
    'get_block_source',
    'get_block_style',
    'list_blocks',
    'render_assembly',
    'render_block',
  ]);

  const result = await client.callTool({
    name: 'analyze_block',
    arguments: { block_id: 'create:windmill_bearing', state: 'facing=south' },
  });
  expect(result.isError).not.toBe(true);
  const text = result.content?.find((item): item is { type: 'text'; text: string } => item.type === 'text')?.text;
  const payload = JSON.parse(text ?? '{}');
  expect(payload.blockId).toBe('create:windmill_bearing');
  expect(payload.model.cuboidCount).toBeGreaterThan(0);
  expect(payload.assets.previewPng).toContain('/api/debug/block/create:windmill_bearing.png');

  const size = await client.callTool({
    name: 'get_block_size',
    arguments: { block_id: 'create:windmill_bearing', state: 'facing=south' },
  });
  const sizeText = size.content?.find((item): item is { type: 'text'; text: string } => item.type === 'text')?.text;
  const sizePayload = JSON.parse(sizeText ?? '{}');
  expect(sizePayload.size).toHaveLength(3);
  expect(sizePayload.cuboidCount).toBeGreaterThan(0);

  await client.close();
});

test('MCP allows validated browser origins and answers CORS preflight', async () => {
  const endpoint = externalUrl ? new URL('/mcp', externalUrl) : new URL('/mcp', server!.url);
  const body = JSON.stringify({
    jsonrpc: '2.0',
    id: 1,
    method: 'initialize',
    params: { protocolVersion: '2025-11-25', capabilities: {}, clientInfo: { name: 'cors-smoke', version: '1.0.0' } },
  });
  const allowed = await fetch(endpoint, {
    method: 'POST',
    headers: { Origin: 'http://localhost:6274', 'Content-Type': 'application/json', Accept: 'application/json, text/event-stream' },
    body,
  });
  expect(allowed.status).toBe(200);
  expect(allowed.headers.get('access-control-allow-origin')).toBe('http://localhost:6274');

  const preflight = await fetch(endpoint, {
    method: 'OPTIONS',
    headers: { Origin: 'http://localhost:6274', 'Access-Control-Request-Method': 'POST' },
  });
  expect(preflight.status).toBe(204);
  expect(preflight.headers.get('access-control-allow-origin')).toBe('http://localhost:6274');
  expect(preflight.headers.get('access-control-allow-methods')).toContain('POST');

  const rejected = await fetch(endpoint, {
    method: 'POST',
    headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json', Accept: 'application/json, text/event-stream' },
    body,
  });
  expect(rejected.status).toBe(403);
});
