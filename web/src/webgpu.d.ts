interface GPUBuffer {
  destroy(): void;
}
interface GPUTextureView {}
interface GPUTexture {
  createView(): GPUTextureView;
  destroy(): void;
}
interface GPUSampler {}
interface GPUBindGroup {}
interface GPUBindGroupLayout {}
interface GPUPipelineLayout {}
interface GPUShaderModule {
  getCompilationInfo?: () => Promise<{ messages: Array<{ type: string; message: string }> }>;
}
interface GPUBlendComponent {
  operation?: 'add' | 'subtract' | 'reverse-subtract' | 'min' | 'max';
  srcFactor?: string;
  dstFactor?: string;
}
interface GPUBlendState {
  color: GPUBlendComponent;
  alpha: GPUBlendComponent;
}
interface GPUColorTargetState {
  format: string;
  blend?: GPUBlendState;
  writeMask?: number;
}
interface GPURenderPipelineDescriptor {
  layout: GPUPipelineLayout | 'auto';
  vertex: {
    module: GPUShaderModule;
    entryPoint: string;
    buffers: unknown[];
  };
  fragment?: {
    module: GPUShaderModule;
    entryPoint: string;
    targets: GPUColorTargetState[];
  };
  primitive?: {
    topology?: string;
    cullMode?: 'none' | 'front' | 'back';
  };
  multisample?: {
    count?: number;
  };
  depthStencil?: {
    format: string;
    depthWriteEnabled?: boolean;
    depthCompare?: string;
  };
}
interface GPURenderPipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}
interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer): void;
  setIndexBuffer(buffer: GPUBuffer, format: 'uint16' | 'uint32'): void;
  drawIndexed(
    indexCount: number,
    instanceCount?: number,
    firstIndex?: number,
    baseVertex?: number,
    firstInstance?: number,
  ): void;
  end(): void;
}
interface GPUCommandEncoder {
  beginRenderPass(desc: unknown): GPURenderPassEncoder;
  finish(): unknown;
}
interface GPUQueue {
  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: ArrayBufferLike | ArrayBufferView, dataOffset?: number, size?: number): void;
  copyExternalImageToTexture(src: { source: ImageBitmap }, dst: { texture: GPUTexture }, size: [number, number]): void;
  submit(buffers: unknown[]): void;
}
interface GPUDevice {
  queue: GPUQueue;
  createShaderModule(desc: { code: string }): GPUShaderModule;
  createBuffer(desc: { size: number; usage: number }): GPUBuffer;
  createTexture(desc: { size: [number, number, number]; format: string; usage: number; sampleCount?: number }): GPUTexture;
  createSampler(desc: { magFilter: string; minFilter: string }): GPUSampler;
  createBindGroupLayout(desc: { entries: unknown[] }): GPUBindGroupLayout;
  createPipelineLayout(desc: { bindGroupLayouts: GPUBindGroupLayout[] }): GPUPipelineLayout;
  createRenderPipeline(desc: GPURenderPipelineDescriptor): GPURenderPipeline;
  createBindGroup(desc: { layout: GPUBindGroupLayout; entries: unknown[] }): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
  pushErrorScope(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope(): Promise<{ message: string } | null>;
  addEventListener(type: string, listener: (ev: { error?: { message?: string } }) => void): void;
  lost: Promise<{ reason: string; message: string }>;
  destroy(): void;
}
interface GPUCanvasContext {
  configure(desc: { device: GPUDevice; format: string; alphaMode: string }): void;
  unconfigure?: () => void;
  getCurrentTexture(): GPUTexture;
}
interface GPU {
  requestAdapter(): Promise<{ requestDevice(): Promise<GPUDevice> } | null>;
  getPreferredCanvasFormat(): string;
}
declare const GPUBufferUsage: { VERTEX: number; INDEX: number; UNIFORM: number; COPY_DST: number };
declare const GPUTextureUsage: { TEXTURE_BINDING: number; COPY_DST: number; RENDER_ATTACHMENT: number };
declare const GPUShaderStage: { VERTEX: number; FRAGMENT: number; COMPUTE: number };
