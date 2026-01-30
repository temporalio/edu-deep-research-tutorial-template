/**
 * Research API Client
 *
 * Handles communication with the FastAPI backend for the deep research agent.
 */
class ResearchClient {
    constructor(baseUrl = 'http://localhost:8234') {
        this.baseUrl = baseUrl;
        this.sessionId = null;
    }

    /**
     * Start a new research session
     * @param {string} query - The research query
     * @returns {Promise<object>} - Session info with session_id and status
     */
    async startResearch(query) {
        const response = await fetch(`${this.baseUrl}/api/start-research`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ query })
        });

        if (!response.ok) {
            throw new Error('Failed to start research');
        }

        const data = await response.json();
        this.sessionId = data.session_id;
        return data;
    }

    /**
     * Get current status of a research session
     * @param {string} sessionId - The session ID (optional, uses stored ID if not provided)
     * @returns {Promise<object>} - Current session status
     */
    async getStatus(sessionId = null) {
        const id = sessionId || this.sessionId;
        if (!id) {
            throw new Error('No session ID available');
        }

        const response = await fetch(`${this.baseUrl}/api/status/${id}`);

        if (!response.ok) {
            throw new Error('Failed to get status');
        }

        return await response.json();
    }

    /**
     * Submit an answer to a clarification question
     * @param {string} answer - The user's answer
     * @param {string} sessionId - The session ID (optional)
     * @param {number} questionIndex - The current question index
     * @returns {Promise<object>} - Updated session info
     */
    async submitAnswer(answer, sessionId = null, questionIndex = 0) {
        const id = sessionId || this.sessionId;
        if (!id) {
            throw new Error('No session ID available');
        }

        const response = await fetch(`${this.baseUrl}/api/answer/${id}/${questionIndex}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ answer })
        });

        if (!response.ok) {
            throw new Error('Failed to submit answer');
        }

        return await response.json();
    }

    /**
     * Get the final research result
     * @param {string} sessionId - The session ID (optional)
     * @returns {Promise<object>} - The research result with report and summary
     */
    async getResult(sessionId = null) {
        const id = sessionId || this.sessionId;
        if (!id) {
            throw new Error('No session ID available');
        }

        const response = await fetch(`${this.baseUrl}/api/result/${id}`);

        if (!response.ok) {
            throw new Error('Result not ready or failed');
        }

        return await response.json();
    }

    /**
     * Generate a PDF from the research report
     * @param {string} sessionId - The session ID (optional)
     * @returns {Promise<object>} - PDF generation result
     */
    async generatePDF(sessionId = null) {
        const id = sessionId || this.sessionId;
        if (!id) {
            throw new Error('No session ID available');
        }

        const response = await fetch(`${this.baseUrl}/api/generate-pdf/${id}`, {
            method: 'POST',
        });

        if (!response.ok) {
            throw new Error('Failed to generate PDF');
        }

        return await response.json();
    }

    /**
     * Poll for status updates
     * @param {string} sessionId - The session ID
     * @param {function} onUpdate - Callback for status updates
     * @param {number} interval - Polling interval in ms
     */
    async pollStatus(sessionId, onUpdate, interval = 2000) {
        const id = sessionId || this.sessionId;

        const poll = async () => {
            try {
                const status = await this.getStatus(id);
                onUpdate(status);

                if (status.status !== 'completed' && status.status !== 'failed') {
                    setTimeout(poll, interval);
                }
            } catch (error) {
                console.error('Polling error:', error);
                setTimeout(poll, interval * 2);
            }
        };

        poll();
    }
}

// Export for browser use
if (typeof window !== 'undefined') {
    window.ResearchClient = ResearchClient;
}
