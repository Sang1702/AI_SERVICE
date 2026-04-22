// 1) Quick sanity check
MATCH (u:User)-[r:INTERACT]->(p:Product)
RETURN u, r, p
LIMIT 50;

// 2) Top users by number of VIEW actions
MATCH (u:User)-[r:INTERACT {action: "view"}]->(:Product)
RETURN u.id AS user_id, count(*) AS views
ORDER BY views DESC
LIMIT 10;

// 3) Hot products by total interactions
MATCH (:User)-[r:INTERACT]->(p:Product)
RETURN p.id AS product_id, count(r) AS interactions
ORDER BY interactions DESC
LIMIT 10;

// 4) Basic recommendation: products interacted by similar users
MATCH (:User {id: "user_1"})-[:INTERACT]->(seed:Product)<-[:INTERACT]-(other:User)-[:INTERACT]->(candidate:Product)
WHERE candidate <> seed
RETURN candidate.id AS product_id, count(*) AS score
ORDER BY score DESC
LIMIT 5;
