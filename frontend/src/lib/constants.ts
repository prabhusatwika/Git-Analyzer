
export const siteConfig = {
  name: "RepoMind AI",
  tagline: "Understand your codebase, one intelligent answer at a time.",
  description:
    "RepoMind AI is a RAG-powered repository assistant that helps developers understand GitHub repositories through intelligent code retrieval, context-aware explanations, and verifiable source citations.",
  url: "https://git-analyzer.dev",
  links: {
    github: "https://github.com",
    docs: "#",
    twitter: "https://twitter.com",
  },
} as const;


/* ========================================
   NAVIGATION
======================================== */

export const navLinks = [
  { label: "Features", href: "#features" },
  { label: "How It Works", href: "#how-it-works" },
  { label: "FAQ", href: "#faq" },
] as const;


/* ========================================
   APPLICATION FEATURES
======================================== */

export const features = [
  {
    title: "Intelligent Repository Indexing",
    description:
      "Connect your GitHub repository and automatically process supported source files into searchable code chunks with file paths, line numbers, and language information.",
    icon: "Database",
  },
  {
    title: "Hybrid Code Retrieval",
    description:
      "Find relevant code using semantic vector search and BM25 keyword retrieval, combined through Reciprocal Rank Fusion for improved relevance.",
    icon: "Search",
  },
  {
    title: "Architecture Understanding",
    description:
      "Explore repository structure, understand relationships between components, and discover how different parts of your codebase work together.",
    icon: "Network",
  },
  {
    title: "Natural Language Queries",
    description:
      "Ask questions about authentication, application architecture, specific files, and code implementations using simple natural language.",
    icon: "MessageSquareText",
  },
  {
    title: "Context-Aware AI Answers",
    description:
      "Receive technical explanations generated using relevant source code, repository context, and carefully selected evidence rather than general AI knowledge alone.",
    icon: "Brain",
  },
  {
    title: "Verifiable Source Citations",
    description:
      "Trace AI-generated explanations back to relevant repository files and line numbers, with citation verification to support reliable code understanding.",
    icon: "FileCheck",
  },
] as const;


/* ========================================
   HOW IT WORKS
======================================== */

export const steps = [
  {
    step: "01",
    title: "Connect your repository",
    description:
      "Sign in with GitHub and select the repository you want to explore. RepoMind AI accesses its supported source files and prepares them for intelligent processing.",
  },
  {
    step: "02",
    title: "Index and understand your code",
    description:
      "Source files are parsed, divided into code chunks, converted into semantic embeddings, and indexed using ChromaDB and BM25 for efficient retrieval.",
  },
  {
    step: "03",
    title: "Ask questions. Explore answers.",
    description:
      "Ask technical questions in natural language. RepoMind AI retrieves relevant code evidence and generates context-aware explanations with source file citations.",
  },
] as const;


/* ========================================
   PRICING — NO ACTIVE PLANS
   Temporary export for compatibility.
======================================== */

export const pricingPlans: readonly {
  name: string;
  price: string;
  period: string;
  description: string;
  features: readonly string[];
  cta: string;
  highlighted: boolean;
}[] = [];


/* ========================================
   TESTIMONIALS — REMOVED
   Temporary export for compatibility.
======================================== */

export const testimonials: readonly {
  quote: string;
  author: string;
  role: string;
  company: string;
}[] = [];


/* ========================================
   FREQUENTLY ASKED QUESTIONS
======================================== */

export const faqs = [
  {
    question: "What is RepoMind AI?",
    answer:
      "RepoMind AI is a Retrieval-Augmented Generation (RAG) application designed to help developers understand GitHub repositories. It retrieves relevant source code and uses it as evidence to generate technical explanations about the repository.",
  },
  {
    question: "How does RepoMind AI process my repository?",
    answer:
      "After you connect a GitHub repository, supported source files are parsed and divided into smaller code chunks. These chunks retain metadata such as file paths, line numbers, and programming languages. Embeddings are generated using the BAAI/bge-small-en-v1.5 model and stored in ChromaDB, alongside a BM25 keyword index.",
  },
  {
    question: "What kinds of questions can I ask?",
    answer:
      "You can ask questions about application architecture, authentication flows, specific files, code implementations, and relationships between different components. For example, you can ask how authentication works or where a particular feature is implemented.",
  },
  {
    question: "How does RepoMind AI find relevant code?",
    answer:
      "RepoMind AI combines semantic vector search through ChromaDB with BM25 keyword-based retrieval. Reciprocal Rank Fusion combines the search results, while evidence filtering, prioritization, and context packing help select relevant code for the AI model.",
  },
  {
    question: "How can I verify the AI-generated answers?",
    answer:
      "RepoMind AI generates explanations using retrieved source code and provides citations pointing to relevant repository files and line numbers. Citation verification helps improve reliability, although AI-generated answers may still contain errors and should be checked against the original code.",
  },
] as const;


/* ========================================
   FOOTER NAVIGATION
======================================== */

export const footerLinks = {
  product: [
    { label: "Features", href: "#features" },
    { label: "How It Works", href: "#how-it-works" },
    { label: "FAQ", href: "#faq" },
  ],
  company: [
    { label: "About", href: "#" },
    { label: "Contact", href: "#" },
  ],
  legal: [
    { label: "Privacy Policy", href: "#" },
    { label: "Terms of Service", href: "#" },
    { label: "Security", href: "#" },
  ],
} as const;
