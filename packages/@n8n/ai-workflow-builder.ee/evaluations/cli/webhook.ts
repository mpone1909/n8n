/**
 * Webhook utilities for sending evaluation results.
 */

import type { RunSummary } from '../harness/harness-types';
import type { EvalLogger } from '../harness/logger';

/**
 * Webhook payload sent after evaluation completes.
 */
export interface WebhookPayload {
	experimentName: string;
	experimentUrl?: string;
	dataset: string;
	suite: string;
	summary: {
		totalExamples: number;
		passed: number;
		failed: number;
		errors: number;
		averageScore: number;
	};
	evaluatorAverages?: Record<string, number>;
	totalDurationMs: number;
	metadata: Record<string, unknown>;
}

/**
 * Validate webhook URL for security.
 * - Must be HTTPS
 * - Must not target localhost or private/internal IP addresses (SSRF prevention)
 */
export function validateWebhookUrl(webhookUrl: string): void {
	const url = new URL(webhookUrl);

	// Enforce HTTPS
	if (url.protocol !== 'https:') {
		throw new Error(`Webhook URL must use HTTPS. Got: ${url.protocol}`);
	}

	const hostname = url.hostname.toLowerCase();

	// Block localhost (including IPv6 with brackets as URL.hostname returns)
	if (
		hostname === 'localhost' ||
		hostname === '127.0.0.1' ||
		hostname === '::1' ||
		hostname === '[::1]'
	) {
		throw new Error('Webhook URL cannot target localhost');
	}

	// Block private/internal IP ranges (SSRF prevention)
	const privateIpPatterns = [
		/^10\.\d{1,3}\.\d{1,3}\.\d{1,3}$/, // 10.0.0.0/8
		/^172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}$/, // 172.16.0.0/12
		/^192\.168\.\d{1,3}\.\d{1,3}$/, // 192.168.0.0/16
		/^169\.254\.\d{1,3}\.\d{1,3}$/, // 169.254.0.0/16 (link-local)
		/^0\.0\.0\.0$/, // 0.0.0.0
	];

	for (const pattern of privateIpPatterns) {
		if (pattern.test(hostname)) {
			throw new Error('Webhook URL cannot target private/internal IP addresses');
		}
	}

	// Block common internal hostnames
	const blockedHostnames = ['internal', 'intranet', 'corp', 'private', 'local'];
	for (const blocked of blockedHostnames) {
		if (hostname === blocked || hostname.endsWith(`.${blocked}`)) {
			throw new Error(`Webhook URL cannot target internal hostname: ${hostname}`);
		}
	}
}

/**
 * Send evaluation results to a webhook URL.
 */
export async function sendWebhookNotification(params: {
	webhookUrl: string;
	summary: RunSummary;
	experimentName: string;
	dataset: string;
	suite: string;
	metadata: Record<string, unknown>;
	logger: EvalLogger;
}): Promise<void> {
	const { webhookUrl, summary, experimentName, dataset, suite, metadata, logger } = params;

	// Validate webhook URL for security
	validateWebhookUrl(webhookUrl);

	const payload: WebhookPayload = {
		experimentName,
		experimentUrl: summary.experimentUrl,
		dataset,
		suite,
		summary: {
			totalExamples: summary.totalExamples,
			passed: summary.passed,
			failed: summary.failed,
			errors: summary.errors,
			averageScore: summary.averageScore,
		},
		evaluatorAverages: summary.evaluatorAverages,
		totalDurationMs: summary.totalDurationMs,
		metadata,
	};

	logger.info(`Sending results to webhook: ${webhookUrl}`);

	const response = await fetch(webhookUrl, {
		method: 'POST',
		headers: {
			'Content-Type': 'application/json',
		},
		body: JSON.stringify(payload),
	});

	if (!response.ok) {
		throw new Error(`Webhook request failed: ${response.status} ${response.statusText}`);
	}

	logger.info(`Webhook notification sent successfully (status: ${response.status})`);
}
