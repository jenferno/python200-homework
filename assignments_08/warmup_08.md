# Week 8 Warmup

## Part 1: Cloud Concepts

### Question 1

Cloud computing allows businesses and individuals to access computing resources, such as servers, storage, and processing power, over the internet. Instead of purchasing and maintaining physical servers, users pay for the resources they actually use through a pay-as-you-go pricing model. Owning physical servers requires a larger upfront investment, ongoing maintenance, and hardware upgrades. Cloud computing provides more flexibility because resources can be increased or decreased depending on the project's needs.

### Question 2

Vertical scaling means increasing the resources of an existing machine, such as adding more RAM, CPU power, or processing capabilities. Horizontal scaling means adding more machines or servers to distribute the workload across multiple systems.

Scenario 1: Horizontal scaling would be the better option because additional servers can distribute incoming traffic and prevent one server from becoming overloaded. This allows the application to handle more users while maintaining performance.

Scenario 2: Vertical scaling would be the better option because upgrading the existing machine with a more powerful GPU and additional RAM could improve its processing capabilities and reduce training time.

Scenario 3:Horizontal scaling would be the better option because multiple machines can process different groups of files at the same time. Distributing the workload would help reduce processing time and make the task more efficient.

### Question 3

Different cloud services provide different levels of management and control. Some provide basic infrastructure, while others offer complete applications or development environments.

Gmail — SaaS: Provides a ready-to-use email application without requiring users to manage the underlying infrastructure.
AWS S3 — IaaS: Provides scalable object storage for files and data without requiring physical storage hardware.
GitHub Codespaces — PaaS: Provides a managed cloud development environment where developers can write and test code.
Snowflake — PaaS: Provides a managed data platform for storing, processing, and analyzing data without managing the underlying infrastructure.
Supabase — BaaS: Provides ready-made backend services, including databases, authentication, and APIs for application development.

IaaS (Infrastructure as a Service): Provides virtual infrastructure, such as computing power, networking, and storage. Users are responsible for managing their operating systems, applications, and data. For example, Azure Virtual Machines allows developers to configure and manage their own virtual servers.

PaaS (Platform as a Service): Provides a managed environment for developing, testing, and deploying applications. The cloud provider manages the underlying infrastructure, allowing developers to focus more on building their applications. GitHub Codespaces is an example of a cloud-based development environment.

SaaS (Software as a Service): Provides fully developed applications that users can access through the internet. The provider manages the application and its infrastructure, while users interact with the software. Gmail is an example because users can send and receive emails without managing the systems that run the service.

### Question 4

Managed data platforms, such as Snowflake and Databricks, provide tools for storing, processing, and analyzing data without requiring users to manage all the underlying infrastructure. Compared to cloud providers like AWS and Google Cloud Platform (GCP), which offer more control over individual infrastructure components, managed platforms handle much of the setup, maintenance, and resource management.

The main advantage is convenience because developers and data teams can spend more time working with data instead of configuring servers and managing infrastructure. However, the tradeoff is having less direct control over certain configurations and being more dependent on the platform's available features and pricing structure.

### Question 5

Cloud computing may not be the most cost-effective option for a company that already owns reliable servers and has predictable computing workloads. In this situation, maintaining existing infrastructure could be cheaper than paying ongoing cloud service fees. Moving to the cloud could introduce additional costs without providing enough benefits to justify the transition.

## Part 2: Cloud Landscape

## Question 1

Amazon Web Services (AWS): AWS offers a wide range of cloud services, including computing, storage, databases, networking, and machine learning. It is used by businesses of different sizes, from startups to large enterprises, because of its flexibility and extensive service offerings.

Microsoft Azure: Azure provides cloud services that integrate well with Microsoft products and technologies. It is commonly used by organizations that already rely on Microsoft tools, such as Windows Server, Microsoft 365, and Active Directory.

Google Cloud Platform (GCP): GCP offers cloud services with a strong focus on data analytics, artificial intelligence, and machine learning. It is useful for businesses that work with large datasets or develop applications that rely on data processing and AI technologies.

### Question 2

Cost: Supabase offers a free tier that allows students to experiment with databases and backend services without immediately having to pay for cloud resources.

Simplicity: Supabase is relatively easy to set up and use, making it a good starting point for developers who are still learning how backend systems work.

Learning focus: Supabase provides built-in backend features, such as database management and authentication. This allows students to focus on application development instead of spending time configuring and maintaining complex cloud infrastructure.

Reflection: When choosing a cloud platform, I would consider the cost, ease of use, and features required for the project. As a beginner, I would prefer a platform like Supabase for smaller projects because it allows me to focus on learning and building applications. For larger projects, I would consider AWS or Azure because they offer more control and a wider range of infrastructure services.

### Question 3

Storing 10 TB of images
Object storage: Amazon S3 would be a suitable choice because it provides scalable object storage for large amounts of files. Images can be stored and retrieved when needed without maintaining physical storage servers.

Running ML training on a GPU for four hours
GPU compute: Amazon EC2 GPU instances would be a good option because they provide access to powerful computing resources for machine learning workloads. The instance can be started when training is needed and stopped afterward to avoid paying for unused computing time.

Hosting an automatically scaling web API
Serverless compute: AWS Lambda would be a suitable option because it automatically runs code in response to incoming requests and adjusts its execution capacity based on demand. This reduces the need to manage and maintain dedicated servers.

Sending data to a large language model
LLM API: The OpenAI API would be a suitable option because it allows developers to send prompts or structured input to a language model and receive generated responses. This makes it possible to add AI-powered features to an application without having to train or host a language model independently.

### Question 4

I would create an inventory management application that tracks product stock levels, monitors sales trends, and identifies items that need to be restocked. I would use Amazon S3 to store uploaded inventory and sales files, Supabase to manage the database and store organized records, and Python to clean and analyze the data before displaying the results in a dashboard.

Consolidating everything under one cloud provider could simplify billing, account management, security, and integration between services. However, I would give up some flexibility in choosing specialized tools that might offer better features or pricing for specific parts of the project. Using multiple providers allows me to select the services that best fit my project's needs rather than limiting myself to one ecosystem.